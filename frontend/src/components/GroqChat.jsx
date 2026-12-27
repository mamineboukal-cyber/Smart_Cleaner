import { useEffect, useRef, useState } from "react";
import { chatPayload } from "../insights.js";
import { chat, generateExample } from "../api.js";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { pretty } from "../predictionFields.js";
import { errorMessage, useLabels } from "../LabelsContext.jsx";

function Spark() {
  return <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" aria-hidden="true">
    <path d="M10 4q1 8 8 9-7 1-8 9-1-8-8-9 7-1 8-9Z M19 2v7m-3.5-3.5h7"/>
  </svg>;
}

export function Reply({ text }) {
  return <div className="markdown"><Markdown remarkPlugins={[remarkGfm]} skipHtml
    disallowedElements={["img","input"]}
    components={{
      table: ({children}) => <div className="md-table" tabIndex={0}><table>{children}</table></div>,
      a: ({href,children}) => /^https?:\/\//i.test(href || "")
        ? <a href={href} target="_blank" rel="noreferrer">{children}</a> : <span>{children}</span>
    }}>{text}</Markdown></div>;
}

function ModelHelp({ guide, close, shared, setShared, busy }) {
  const t = useLabels();
  const [row, setRow] = useState(null);
  const [pending, setPending] = useState(false);
  const [error, setError] = useState("");
  const context = JSON.stringify(guide.context);
  const attached = shared === context;
  async function generate() {
    setPending(true);
    setError("");
    setRow(null);
    try {
      const result = await generateExample(guide.id);
      setRow(result.row);
    } catch (err) {
      setError(errorMessage(t,err));
    } finally {
      setPending(false);
    }
  }
  return <section className="model-help">
    <small>{t("ui.guide.model")} · {t("ui.train."+guide.context.model)}</small>
    <h3>{pretty(guide.context.target)}</h3>
    <details>
      <summary>{t("ui.guide.preview")}</summary>
      <pre>{JSON.stringify(guide.context,null,2)}</pre>
    </details>
    <p>{t("ui.guide.consent")}</p>
    <button className="btn btn-primary" disabled={pending || busy} onClick={generate}>
      {t(pending ? "ui.guide.generating" : "ui.guide.generate")}
    </button>
    {context.length <= 3800 ? <label><input type="checkbox" disabled={busy} checked={attached}
      onChange={e => setShared(e.target.checked ? context : "")} /> {t("ui.guide.share")}</label>
      : <p>{t("ui.guide.large")}</p>}
    {row && <div className="example-preview">
      <strong>{t("ui.guide.synthetic")}</strong>
      <dl>{Object.entries(row).map(([name,value]) => <div key={name}>
        <dt title={name}>{pretty(name)}</dt><dd>{String(value)}</dd>
      </div>)}</dl>
      <p>{t("ui.guide.replace")}</p>
      <button className="btn" onClick={() => {
        if (guide.fill(row)) close();
        else setError(t("ui.guide.retry"));
      }}>{t("ui.guide.fill")}</button>
    </div>}
    {error && <p role="alert">{error}</p>}
  </section>;
}

export default function GroqChat({ attachment, guide }) {
  const t = useLabels();
  const [shared, setShared] = useState("");
  const modelAttached = !!guide && shared === JSON.stringify(guide.context);
  const approved = modelAttached || (shared && shared === attachment) ? shared : "";
  const [open, setOpen] = useState(false);
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const log = useRef(null);
  const input = useRef(null);
  const toggle = useRef(null);
  useEffect(() => {
    if (log.current) log.current.scrollTop = log.current.scrollHeight;
  }, [messages, busy]);

  useEffect(() => {
    if (open) {
      input.current?.focus();
      if (guide && log.current) log.current.scrollTop = 0;
    }
  }, [open, guide]);

  async function send(e) {
    e.preventDefault();
    if (!draft.trim() || busy) return;
    const next = [...messages, { role: "user", content: draft.trim() }];
    setBusy(true);
    setError("");
    setDraft("");
    setMessages(next);
    try {
      const { reply } = await chat(chatPayload(next, approved));
      setMessages([...next, { role: "assistant", content: reply, privateContext: !!approved }]);
      setShared("");
    } catch (err) {
      setError(errorMessage(t, err));
      setMessages(messages);
      setDraft(draft);
    } finally {
      setBusy(false);
      input.current?.focus();
    }
  }

  function close() {
    setShared("");
    setOpen(false);
    toggle.current?.focus();
  }

  return <>
    <button ref={toggle} className="chat-toggle btn btn-primary" aria-expanded={open} aria-controls="groq"
      onClick={() => open ? close() : setOpen(true)}><Spark />Groq</button>
    <aside id="groq" className={"groq" + (open ? " mobile-open" : "")} aria-label={t("ui.chat.title")}
      onKeyDown={e => { if (e.key === "Escape" && open) close(); }}>
      <div className="chat-head"><span className="spark"><Spark /></span><h2>{t("ui.chat.title")}</h2>
        <button className="btn btn-quiet clear" disabled={busy} onClick={() => { setShared(""); setMessages([]); setError(""); setDraft(""); }}>{t("ui.chat.clear")}</button>
        <button className="btn chat-close" onClick={close} aria-label={t("ui.dismiss")}>×</button>
      </div>
      <div ref={log} role="log" className="chat-log">
        {guide && open && <ModelHelp key={guide.id} guide={guide} close={close} shared={shared} setShared={setShared} busy={busy} />}
        {!messages.length && !guide && <div className="chat-intro">
          <h3>{t("ui.chat.welcome")}</h3><p>{t("ui.chat.about")}</p>
          {[1,2,3].map(i => <button key={i} onClick={() => { setDraft(t("ui.chat.q" + i)); input.current.focus(); }}>
            {t("ui.chat.q" + i)}<span aria-hidden="true">↗</span></button>)}
        </div>}
        {messages.map((m,i) => <div className={"bubble " + m.role} key={i}>
          <strong>{m.role === "user" ? t("ui.chat.you") : "Groq"}</strong>
          {m.role === "user" ? <p>{m.content}</p> : <Reply text={m.content} />}</div>)}
        {busy && <p role="status">{t("ui.chat.wait")}</p>}
        {error && <p className="alert alert-error" role="alert">{error}</p>}
      </div>
      <form className="composer" onSubmit={send}>
        {modelAttached && <p>{t("ui.guide.attached")}</p>}
        {attachment && <details className="share-summary">
          <summary>{t(approved === attachment ? "ui.dash.attached" : "ui.dash.preview")}</summary>
          <pre>{JSON.stringify(JSON.parse(attachment), null, 2)}</pre>
          <label><input type="checkbox" disabled={busy} checked={approved === attachment} onChange={e => setShared(e.target.checked ? attachment : "")} /> {t("ui.dash.share")}</label>
        </details>}
        <div><textarea ref={input} rows={2} maxLength={4000} value={draft} readOnly={busy}
          placeholder={t("ui.chat.ask")} aria-label={t("ui.chat.ask")} onChange={e => setDraft(e.target.value)}
          onKeyDown={e => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) send(e); }} />
          <button className="btn btn-primary" disabled={busy || !draft.trim()} aria-label={t("ui.chat.send")}>
            <svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true"><path d="M10 18V2m-7 7 7-7 7 7"/></svg>
          </button></div>
        <p>{t("ui.chat.privacy")}</p>
      </form>
    </aside>
  </>;
}
