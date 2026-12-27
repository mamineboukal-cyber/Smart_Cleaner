import { useEffect, useRef, useState } from "react";
import { Performance } from "../components/PredictionHelp.jsx";
import { formValues, pretty, unit } from "../predictionFields.js";
import { getGuide, listModels, predict, train } from "../api.js";
import { errorMessage, useLabels } from "../LabelsContext.jsx";

function TrainingForm({ state, onSaved }) {
  const t = useLabels();
  const { config, sessionId, choices } = state;
  const options = ["tree", "forest", "knn", config.task === "classification" ? "logistic" : "linear"];
  const [models, setModels] = useState(["tree", "forest"]);
  const [method, setMethod] = useState("all");
  const [derived, setDerived] = useState([]);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const fields = config.predictors;
  const binary = config.classes.length === 2;

  async function submit(e) {
    e.preventDefault();
    const form = new FormData(e.currentTarget);
    const request = { session_id: sessionId, revision: config.revision, choices, models, method, derived,
      balancing: form.get("balancing") || "none",
      tune: form.has("tune"), intercept: form.has("intercept"), positive: form.get("positive") };
    for (const key of ["folds", "depth", "trees", "neighbors", "regularization", "k"]) {
      if (form.has(key)) request[key] = Number(form.get(key));
    }
    setBusy(true);
    setError("");
    try {
      onSaved(await train(request));
    } catch (err) {
      setError(errorMessage(t, err));
    } finally {
      setBusy(false);
    }
  }

  function update(i, key, value) {
    setDerived(rows => rows.map((row,j) => i === j ? { ...row, [key]: value } : row));
  }

  return <form className="panel train-form" onSubmit={submit}>
    <fieldset disabled={busy}>
      <legend>{t("ui.train.models")}</legend>
      <p className="help">{t("ui.train.help")}</p>
      <div className="model-options">{options.map(m => <label key={m}>
        <input type="checkbox" checked={models.includes(m)} onChange={e => setModels(e.target.checked
          ? [...models,m] : models.filter(x => x !== m))} /> {t("ui.train." + m)}
      </label>)}</div>
      <div className="model-fields">
        {binary && <label>{t("ui.ml.positive")}<select name="positive" defaultValue={config.classes[1]}>
          {config.classes.map(c => <option key={c}>{c}</option>)}</select></label>}
        <label>{t("ui.ml.folds")}<input name="folds" type="number" required min="2" max="10" defaultValue="5" /></label>
        {config.task === "classification" && <label>{t("ui.train.balancing")}
          <select name="balancing" defaultValue="none" aria-describedby="balance-help">
            <option value="none">{t("ui.train.noneBalancing")}</option>
            <option value="smote">{t("ui.train.smote")}</option>
            <option value="smotenc">{t("ui.train.smotenc")}</option>
          </select>
        </label>}
        {(models.includes("tree") || models.includes("forest")) && <label>{t("ui.train.depth")}
          <input name="depth" type="number" required min="1" max="32" defaultValue="8" /></label>}
        {models.includes("forest") && <label>{t("ui.train.trees")}
          <input name="trees" type="number" required min="1" max="1000" defaultValue="100" /></label>}
        {models.includes("knn") && <label>{t("ui.train.neighbors")}
          <input name="neighbors" type="number" required min="1" defaultValue="5" /></label>}
        {models.includes("logistic") && <label>{t("ui.train.regularization")}
          <input name="regularization" type="number" step="any" required min="0.00001" max="10000" defaultValue="1" /></label>}
        <label>{t("ui.train.selection")}<select value={method} onChange={e => setMethod(e.target.value)}>
          {["all","filter","wrapper","embedded"].map(v => <option value={v} key={v}>{t("ui.train."+v)}</option>)}
        </select></label>
        {method !== "all" && <label>{t("ui.train.k")}<input type="number" name="k" required min="1" defaultValue="3" /></label>}
      </div>
      {config.task === "classification" && <p id="balance-help" className="help">{t("ui.train.balanceHelp")}</p>}
      {models.includes("linear") && <label><input type="checkbox" name="intercept" defaultChecked /> {t("ui.train.intercept")}</label>}
      <label><input type="checkbox" name="tune" defaultChecked /> {t("ui.train.tune")}</label>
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
      <button className="btn btn-primary" disabled={!models.length}>{t(busy ? "ui.ml.wait" : "ui.train.start")}</button>
      {error && <p role="alert" className="alert alert-error">{error}</p>}
    </fieldset>
  </form>;
}

export function PredictionField({ name, type, index, options, hint, value, change }) {
  const t = useLabels();
  const sample = hint?.integer ? Math.round(hint.example) : hint?.example;
  const suffix = unit(name);
  const props = {name:"v"+index, required:true, value, onChange:e => change?.(e.target.value)};
  return <label className="prediction-field">
    <span title={name}>{pretty(name)} {suffix && <small>{suffix}</small>}</span>
    {options?.length
      ? <select {...props}>
          <option value="" disabled>{t("ui.dash.choose")}</option>
          {options.map((v,i) => <option key={i} value={i}>{String(v)}</option>)}
        </select>
      : <input {...props} type={type} step={type === "number" ? "any" : undefined}
          placeholder={sample != null ? t("ui.guide.example", {value:sample}) : undefined} />}
    {hint && <small>{t("ui.guide.range")} {hint.low.toLocaleString()} – {hint.high.toLocaleString()} {suffix}</small>}
  </label>;
}

export function Predictor({ model, onGuide }) {
  const t = useLabels();
  const [answer, setAnswer] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [schema, setSchema] = useState(null);
  const [values, setValues] = useState([]);
  const form = useRef(null);
  const options = schema?.options;
  useEffect(() => {
    let active = true;
    getGuide(model.id).then(data => {
      if (!active) return;
      const mapped = new Map(Object.entries(data.options));
      setSchema({...data, options:mapped});
      onGuide?.({id:model.id, context:data.context, fill(row) {
        if (!active || form.current?.querySelector("fieldset")?.disabled) return false;
        setValues(formValues(model, mapped, row));
        setAnswer(null);
        setError("");
        form.current?.scrollIntoView({block:"center"});
        return true;
      }});
    }).catch(err => {
      if (active) { setError(err.message); setSchema({options:new Map()}); }
    });
    return () => { active = false; onGuide?.(null); };
  }, [model, onGuide]);
  async function submit(e) {
    e.preventDefault();
    const data = new FormData(e.currentTarget);
    const row = Object.fromEntries(Object.entries(model.inputs).map(([key,type], i) => {
      const v = data.get("v"+i);
      return [key, options.has(key) ? options.get(key)[Number(v)] : type === "number" ? Number(v) : v];
    }));
    setBusy(true);
    setError("");
    setAnswer(null);
    try {
      setAnswer(await predict({ model_id: model.id, rows: [row] }));
    } catch (err) {
      setError(errorMessage(t, err));
    } finally {
      setBusy(false);
    }
  }
  return <>
    <Performance model={model} />
    <details className="technical">
      <summary>{t("ui.guide.technical")}</summary>
      <p>Model ID <code>{model.id}</code></p>
      {model.run && <p>MLflow <code>{model.run}</code></p>}
      <code>{Object.keys(model.inputs).join(", ")}</code>
    </details>
    <details>
      <summary>{t("ui.train.validation")}</summary>
      <div className="table-scroll"><table className="data-table">
        <thead><tr><th>{t("ui.ml.model")}</th><th>{t("ui.train.parameters")}</th><th>{model.metric}</th><th>{t("ui.ml.folds")}</th></tr></thead>
        <tbody>{model.trials.map((r,i) => <tr key={i}>
          <th>{t("ui.train."+r.model)}</th><td>{Object.entries(r.params).map(([k,v]) => k+" = "+v).join(", ")}</td>
          <td>{r.score.toFixed(4)}</td><td>{r.scores.map(v => v.toFixed(3)).join(" / ")}</td>
        </tr>)}</tbody>
      </table></div>
    </details>
    <form ref={form} className="train-form predict-form" onSubmit={submit}>
      <h3>{t("ui.guide.new")}</h3>
      <p className="help">{t("ui.guide.review")}</p>

      <fieldset disabled={busy || !options} className="model-fields">{Object.entries(model.inputs).map(([name,type],i) =>
        <PredictionField key={name} name={name} type={schema?.context?.inputs[name]?.type === "category" ? type : schema?.context?.inputs[name]?.type || type}
          index={i} options={options?.get(name)} hint={schema?.hints?.[name]}
          value={values[i] ?? ""} change={v => { setValues(old => { const next = [...old]; next[i]=v; return next; }); setAnswer(null); }} />)}</fieldset>
      <button className="btn btn-primary" disabled={busy || !options}>{t(busy ? "ui.ml.wait" : "ui.train.predict")}</button>
      {error && <p className="alert alert-error" role="alert">{error}</p>}
      {answer && <div role="status" className="prediction">
        <strong>{t("ui.train.output")} · {answer.predictions[0]}</strong>
        {answer.classes?.map((c,i) => <div key={c}>{c} · {(100 * answer.probabilities[0][i]).toFixed(1)}%</div>)}
      </div>}
    </form>
  </>;
}

export default function TrainingTab({ state, onRun, onGuide }) {
  const t = useLabels();
  const [saved, setSaved] = useState([]);
  const [selected, setSelected] = useState("");
  const [status, setStatus] = useState("");
  const [refresh, setRefresh] = useState(0);
  useEffect(() => {
    let active = true;
    listModels().then(rows => {
      if (active) setSaved(rows);
    }).catch(err => {
      if (active) setStatus(err.message);
    });
    return () => { active = false; };
  }, [refresh]);
  const active = saved.find(m => m.id === selected) || saved[0];
  function onSaved(info) {
    onRun?.(info);
    setSaved(rows => [info, ...rows]);
    setSelected(info.id);
    setRefresh(v => v + 1);
    setStatus(info.run ? t("ui.guide.saved") : t("ui.train.local"));
  }
  return <div className="tab-panel">
    <h2>{t("ui.train.title")}</h2>
    {state.config?.task && <TrainingForm state={state} onSaved={onSaved} />}
    <section className="panel saved-models">
      <div className="split-title"><h3>{t("ui.train.saved")}</h3>
        <button className="btn" onClick={() => { setStatus(""); setRefresh(v => v + 1); }}>{t("ui.train.reload")}</button></div>
      {status && <p role="status">{status}</p>}
      {active ? <>
        <select aria-label={t("ui.train.saved")} value={active.id} onChange={e => { setSelected(e.target.value); setStatus(""); }}>
          {saved.map(m => <option key={m.id} value={m.id}>{pretty(m.target)} · {t("ui.train."+m.model)} · {new Date(m.time * 1000).toLocaleString()}</option>)}
        </select>
        {active.config?.balancing && active.config.balancing !== "none" &&
          <p className="help">{t("ui.train.synthetic", {method:active.config.balancing.toUpperCase(), count:active.synthetic_rows})}</p>}
        <Predictor key={active.id} model={active} onGuide={onGuide} />
      </> : <p className="help">{t("ui.train.empty")}</p>}
    </section>
  </div>;
}
