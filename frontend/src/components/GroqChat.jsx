import { useEffect, useRef, useState } from "react";
import { chatPayload } from "../insights.js";
import { chat } from "../api.js";
import { errorMessage, useLabels } from "../LabelsContext.jsx";

function Spark() {
  return <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinejoin="round" aria-hidden="true">
    <path d="M10 4q1 8 8 9-7 1-8 9-1-8-8-9 7-1 8-9Z M19 2v7m-3.5-3.5h7"/>
  </svg>;
}

export default function GroqChat({ attachment }) {
  const t = useLabels();
  const [shared, setShared] = useState("");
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
  }, [messages, busy, open]);

  useEffect(() => {
    if (open) input.current?.focus();
  }, [open]);

  async function send(e) {
    e.preventDefault();
    if (!draft.trim() || busy) return;
    const next = [...messages, { role: "user", content: draft.trim() }];
    setBusy(true);
    setError("");
    setDraft("");
    setMessages(next);
    try {
      const { reply } = await chat(chatPayload(next, shared));
      setMessages([...next, { role: "assistant", content: reply, privateContext: !!shared }]);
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
        {!messages.length && <div className="chat-intro">
          <h3>{t("ui.chat.welcome")}</h3><p>{t("ui.chat.about")}</p>
          {[1,2,3].map(i => <button key={i} onClick={() => { setDraft(t("ui.chat.q" + i)); input.current.focus(); }}>
            {t("ui.chat.q" + i)}<span aria-hidden="true">↗</span></button>)}
        </div>}
        {messages.map((m,i) => <div className={"bubble " + m.role} key={i}>
          <strong>{m.role === "user" ? t("ui.chat.you") : "Groq"}</strong><p>{m.content}</p></div>)}
        {busy && <p role="status">{t("ui.chat.wait")}</p>}
        {error && <p className="alert alert-error" role="alert">{error}</p>}
      </div>
      <form className="composer" onSubmit={send}>
        {attachment && <details className="share-summary">
          <summary>{t(shared ? "ui.dash.attached" : "ui.dash.preview")}</summary>
          <pre>{JSON.stringify(JSON.parse(shared || attachment), null, 2)}</pre>
          <label><input type="checkbox" disabled={busy} checked={!!shared} onChange={e => setShared(e.target.checked ? attachment : "")} /> {t("ui.dash.share")}</label>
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
