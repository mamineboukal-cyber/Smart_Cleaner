import { useState } from "react";
import { getHistory, advice, pearson, previewSelection } from "../api.js";
import { errorMessage, useLabels } from "../LabelsContext.jsx";

function Ordering({ column, labels, choices, request, onChoice }) {
  const t = useLabels();
  const [order, setOrder] = useState(() => choices._order ? choices._order.split(",").map(Number) : labels.map((_, i) => i));
  const [message, setMessage] = useState("");
  const [busy, setBusy] = useState(false);

  async function ask() {
    setBusy(true);
    try {
      const response = await advice({ ...request, column, choices });
      setMessage(response.status + " · " + response.reason);
      if (response.status === "ordinal") setOrder(response.order);
    } catch (err) {
      setMessage(errorMessage(t, err));
    } finally {
      setBusy(false);
    }
  }

  function move(i, delta) {
    const next = [...order];
    next.splice(i + delta, 0, ...next.splice(i, 1));
    setOrder(next);
  }

  return <>
    <p className="help">{t("ui.ml.share")}</p>
    <button className="btn" disabled={busy} onClick={ask}>{t(busy ? "ui.ml.wait" : "ui.ml.ask")}</button>
    <p role="status">{message}</p>
    <ol style={{ maxHeight: 260, overflow: "auto", paddingLeft: 36 }}>
      {order.map((id, i) => <li key={id}>
        <button className="btn btn-quiet" disabled={busy || !i} aria-label={t("ui.ml.up", { label: labels[id] })} onClick={() => move(i, -1)}>↑</button>
        <button className="btn btn-quiet" disabled={busy || i === order.length - 1} aria-label={t("ui.ml.down", { label: labels[id] })} onClick={() => move(i, 1)}>↓</button>
        {labels[id]}
      </li>)}
    </ol>
    <button className="btn" disabled={busy} onClick={() => {
      onChoice(column, "_order", order.join(","));
      onChoice(column, "encoding", "ordinal");
    }}>{t(choices.encoding === "ordinal" && choices._order === order.join(",") ? "ui.ml.confirmed" : "ui.ml.confirm")}</button>
    <button className="btn" onClick={() => onChoice(column, "encoding", "onehot")}>{t("ui.ml.nominal")}</button>
  </>;
}

function History({ sessionId }) {
  const [rows, setRows] = useState([]);
  const [status, setStatus] = useState("");
  const t = useLabels();
  async function load() {
    setStatus(t("ui.ml.wait"));
    try {
      const data = await getHistory(sessionId);
      const runs = data.rows.filter(row => row.method === "Pearson");
      setRows(runs);
      setStatus(data.offline ? t("ui.ml.offline") : runs.length ? "" : t("ui.ml.no_runs"));
    } catch (err) {
      setStatus(errorMessage(t, err));
    }
  }
  return <section className="panel">
    <div className="split-title"><h3>{t("ui.ml.history")}</h3><button className="btn" onClick={load}>{t("ui.ml.refresh")}</button></div>
    <p role="status">{status}</p>
    {rows.map(r => <details key={r.id}><summary>{new Date(r.time * 1000).toLocaleString()} · {r.model} · {r.metric} {r.score.toFixed(4)}</summary>
      <p>{r.target} · {r.features.join(", ")}</p><small>{r.run || t("ui.ml.offline")}</small></details>)}
  </section>;
}

export function Diagnostics({ result }) {
  const t = useLabels();
  const { rows, winner, classes, best, metric, stability, folds } = result;
  const [model, setModel] = useState(winner);
  const top = rows[best[model].iteration];
  const matrix = top.matrices[model];
  const max = Math.max(0.000001, ...rows.flatMap(r => Object.values(r.mean)));
  return <div className="diagnostics">
    <div className="split-title"><h4>{metric} · {t(metric === "RMSE" ? "ui.ml.lower" : "ui.ml.higher")}</h4>
      <select aria-label={t("ui.ml.model")} value={model} onChange={e => setModel(e.target.value)}>
        {Object.keys(best).map(m => <option key={m}>{m}</option>)}
      </select></div>
    <p className="help">{t("ui.ml.k")} · {model}</p>
    {rows.map(r => <div className="bar-row" key={r.k}>
      <span>{r.k}</span><meter min="0" max={max} value={r.mean[model]} aria-label={metric + " " + r.k} />
      <strong>{r.mean[model].toFixed(4)}</strong></div>)}
    <p>{t("ui.ml.folds")} · {top.scores[model].map(v => v.toFixed(4)).join(" / ")}</p>
    {matrix && <><h4>{t("ui.ml.matrix")}</h4>
      <div className="table-scroll"><table className="data-table">
        <thead><tr><th>{t("ui.ml.axes")}</th>{classes.map(c => <th key={c}>{c}</th>)}</tr></thead>
        <tbody>{matrix.map((row,i) => <tr key={classes[i]}><th>{classes[i]}</th>
          {row.map((v,j) => <td className={i === j ? "correct" : ""} key={classes[j]}>{v}</td>)}</tr>)}</tbody>
      </table></div></>}
    <h4>{t("ui.ml.stability", { model: winner, k: best[winner].features.length })}</h4>
    {Object.entries(stability).sort((a,b) => b[1]-a[1]).map(([c,n]) =>
      <div className="bar-row stability" key={c}><span>{c}</span>
        <meter aria-label={c} min="0" max={folds} value={n} /><strong>{n}/{folds}</strong></div>)}
  </div>;
}

function Results({ result, onSelectFeatures, positive }) {
  const t = useLabels();
  const top = result.best[result.winner];
  const models = Object.keys(result.best);
  return <>
    <h3>{t("ui.ml.best", { model: result.winner, metric: result.metric, score: top.score.toFixed(4), folds: result.folds })}</h3>
    <p>{top.features.join(" · ")}</p>
    <Diagnostics result={result} />
    <div className="table-scroll"><table className="data-table">
      <thead><tr><th>{t("ui.ml.k")}</th><th>{t("ui.ml.removed")}</th>{models.map(m => <th key={m}>{m}</th>)}</tr></thead>
      <tbody>{result.rows.map((row, i) => <tr key={row.k}>
        <th>{row.k}</th><td>{i ? result.rows[i-1].features.at(-1) : "—"}</td>
        {models.map(m => <td className="num" key={m}>{result.best[m].iteration === i
          ? <strong>{row.mean[m].toFixed(4)}</strong> : row.mean[m].toFixed(4)}</td>)}
      </tr>)}</tbody>
    </table></div>
    <p className="help">{t(result.run ? "ui.ml.tracked" : "ui.ml.offline", { id: result.run })}</p>
    <a className="btn" download="log.txt" href={"data:text/plain;charset=utf-8," + encodeURIComponent(result.log)}>{t("ui.ml.download")}</a>
    <button className="btn btn-primary" onClick={() => onSelectFeatures({ k: top.features.length, folds:result.folds, positive })}>{t("ui.ml.use")}</button>
  </>;
}

function Search({ request, task, classes, choices, onSelectFeatures, onRun }) {
  const t = useLabels();
  const [positive, setPositive] = useState(classes[1]);
  const [folds, setFolds] = useState(5);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  async function run() {
    setBusy(true);
    setError("");
    setResult(null);
    try {
      const data = await pearson({ ...request, choices, positive, folds });
      setResult(data);
      onRun?.({id:data.id, time:Date.now()/1000, model:data.winner, method:"Pearson", positive,
        metric:data.metric, folds:data.folds, ...data.best[data.winner]});
    } catch (err) {
      setError(errorMessage(t, err));
    } finally {
      setBusy(false);
    }
  }

  return <section className="panel">
    <h3>{t("ui.ml.title")}</h3>
    {!task ? <p>{t("ui.ml.binary")}</p> : <>
      <p className="help">{t("ui.ml.help")}</p>
      <div style={{ display: "flex", gap: 16, alignItems: "end", flexWrap: "wrap", marginBlock: 16 }}>
        {classes.length === 2 && <label>{t("ui.ml.positive")} <select disabled={busy} value={positive} onChange={e => { setPositive(e.target.value); setResult(null); }}>
          {classes.map(v => <option key={v}>{v}</option>)}
        </select></label>}
        <label>{t("ui.ml.folds")} <select disabled={busy} value={folds} onChange={e => { setFolds(Number(e.target.value)); setResult(null); }}>
          {[2,3,4,5,6,7,8,9,10].map(v => <option key={v}>{v}</option>)}
        </select></label>
        <button className="btn btn-primary" disabled={busy} onClick={run}>{t(busy ? "ui.ml.wait" : "ui.ml.run")}</button>
      </div>
      {error && <p role="alert">{error}</p>}
      {result && <Results positive={positive} result={result} onSelectFeatures={onSelectFeatures} />}
    </>}
  </section>;
}

export function OrderingPanel({ state, onChoice }) {
  const t = useLabels();
  const { choices, sessionId, config, eda } = state;
  const request = { session_id: sessionId, revision: config.revision };
  const columns = Object.keys(eda.catalog).filter(c => eda.catalog[c].eligible && !Object.values(choices[c] || {}).includes("drop_column"));
  const [selected, setSelected] = useState("");
  const column = columns.includes(selected) ? selected : columns[0];
  return <div className="tab-panel">

    {column && <details className="panel">
      <summary>{t("ui.ml.order")}</summary>
      <label>{t("ui.ml.column")} <select value={column} onChange={e => setSelected(e.target.value)}>
        {columns.map(c => <option key={c}>{c}</option>)}
      </select></label>
      <Ordering key={column} column={column} labels={eda.catalog[column].labels} choices={choices[column] || {}} request={request} onChoice={onChoice} />
    </details>}
  </div>;
}

export default function ScienceTab({ state, onPlan, onRun, next }) {
  const t = useLabels();
  const { config, sessionId, choices, plan } = state;
  const { derived, method, k } = plan;
  const fields = config.predictors.filter(c => !Object.values(choices[c] || {}).includes("drop_column"));
  const request = { session_id:sessionId, revision:config.revision, derived };
  const setDerived = value => onPlan({ ...plan, derived:value });
  function update(i, key, value) {
    setDerived(derived.map((row,j) => i === j ? { ...row, [key]: value } : row));
  }

  return <div className="tab-panel">
    <h2>{t("ui.flow.features")}</h2>
    <section className="panel train-form">
      {fields.length > 0 && <details>
        <summary>{t("ui.train.derived")} ({derived.length})</summary>
        {derived.map((row,i) => <div className="model-fields formula" key={i}>
          <label>{t("ui.train.name")}<input required value={row.name} maxLength={80} onChange={e => update(i,"name",e.target.value)} /></label>
          {["left","operation","right"].map(key => <label key={key}>{t("ui.train."+key)}
            <select value={row[key]} onChange={e => update(i,key,e.target.value)}>
              {(key === "operation" ? ["+","-","*","/"] : fields).map(v => <option key={v}>{v}</option>)}
            </select></label>)}
          <button className="btn" type="button" onClick={() => setDerived(derived.filter((_,j) => j !== i))}>{t("ui.train.remove")}</button>
        </div>)}
        <button type="button" className="btn" disabled={derived.length >= 12} onClick={() => setDerived([...derived,
          { name: "", left: fields[0], operation: "+", right: fields[1] ?? fields[0] }])}>{t("ui.train.add")}</button>
      </details>}

      <div className="model-fields">
        <label>{t("ui.train.selection")}<select value={method} onChange={e => onPlan({...plan, k:k || 3, method:e.target.value})}>
          {["all","filter","wrapper","embedded","pearson"].map(v => <option value={v} key={v}>{t("ui.train."+v)}</option>)}
        </select></label>
        {method !== "all" && <label>{t("ui.train.k")}<input type="number" min="1" value={k}
          onChange={e => onPlan({...plan, k:Number(e.target.value)})}/></label>}
      </div>
      <Preview key={JSON.stringify(plan)} body={{...request, choices, method, k}} next={next}/>
    </section>
    <Search onRun={onRun} task={config.task} key={JSON.stringify([choices,derived])} request={request}
      choices={choices} classes={config.classes} onSelectFeatures={selection => {
        onPlan({...plan, method:"pearson", ...selection});
        next();
      }}/>
    <History sessionId={sessionId} />
  </div>;
}

function Preview({ body, next }) {
  const t = useLabels();
  const [rows, setRows] = useState([]);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  async function preview() {
    setBusy(true);
    setError("");
    try { setRows(await previewSelection(body)); }
    catch (err) { setError(errorMessage(t, err)); }
    finally { setBusy(false); }
  }
  return <>
    <p className="help">{t("ui.flow.previewHelp")}</p>
    <div className="actions">
      <button className="btn" disabled={busy || body.k < 1} onClick={preview}>{t("ui.flow.preview")}</button>
      <button className="btn btn-primary" disabled={busy || body.k < 1} onClick={next}>{t("ui.flow.train")}</button>
    </div>
    {error && <p role="alert">{error}</p>}
    {!!rows.length && <div className="table-scroll feature-preview"><table className="data-table">
      <thead><tr><th>{t("ui.ml.column")}</th><th>{t("ui.flow.score")}</th><th>{t("ui.flow.kept")}</th></tr></thead>
      <tbody>{rows.map(row => <tr key={row.name}><th>{row.name}</th>
        <td>{row.score?.toFixed(4) ?? "—"}</td><td>{row.selected ? "✓" : "—"}</td></tr>)}</tbody>
    </table></div>}
  </>;
}
