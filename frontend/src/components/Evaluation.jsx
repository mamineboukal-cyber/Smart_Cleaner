import { useState } from "react";
import { useLabels } from "../LabelsContext.jsx";
import { Performance } from "./PredictionHelp.jsx";

export default function Evaluation({ model, onPredict }) {
  const t = useLabels();
  const [index, setIndex] = useState(0);
  const [line, setLine] = useState(0);
  const trial = model.trials[index];
  const diag = trial.evaluation;
  const curve = diag?.curves?.[line];
  return <>
    <Performance model={model} />
    <div className="split-title">
      <h3>{t("ui.train.validation")}</h3>
      <button className="btn btn-primary" onClick={onPredict}>{t("ui.flow.useWinner")}</button>
    </div>
    <p className="help">{t("ui.flow.metrics")}</p>
    <div className="table-scroll"><table className="data-table">
      <thead><tr><th>{t("ui.ml.model")}</th><th>{model.metric} ± σ</th>
        {Object.keys(diag?.metrics || {}).map(k => <th key={k}>{k}</th>)}
        <th>{t("ui.train.parameters")}</th><th>{t("ui.ml.folds")}</th></tr></thead>
      <tbody>{model.trials.map((r,i) => <tr key={i}>
        <th><button className="btn" aria-pressed={index === i} onClick={() => { setIndex(i); setLine(0); }}>
          {i+1} · {t("ui.train."+r.model)}</button></th>
        <td>{r.score.toFixed(4)} {r.std != null && "± "+r.std.toFixed(3)}</td>
        {Object.entries(r.evaluation?.metrics || {}).map(([k,v]) => <td key={k}>{v.toFixed(4)}</td>)}
        <td>{Object.entries(r.params).map(([k,v]) => k+" = "+v).join(", ")}</td>
        <td>{r.scores.map(v => v.toFixed(3)).join(" / ")}</td>
      </tr>)}</tbody>
    </table></div>
    {!diag && <p className="help">{t("ui.flow.legacy")}</p>}
    {curve && <>
      <h3>{index+1} · {t("ui.train."+trial.model)}</h3>
      <div className="eval-grid">
        <div className="table-scroll"><h4>{t("ui.ml.matrix")}</h4>
          <table className="data-table"><thead><tr><th>{t("ui.ml.axes")}</th>
            {diag.classes.map(c => <th key={c}>{c}</th>)}</tr></thead>
            <tbody>{diag.matrix.map((row,i) => <tr key={i}><th>{diag.classes[i]}</th>
              {row.map((v,j) => <td key={j} className={i === j ? "correct" : ""}>{v}</td>)}</tr>)}</tbody>
          </table>
        </div>
        <div>
          <label>ROC · AUC {curve.area.toFixed(3)}
            <select value={line} onChange={e => setLine(Number(e.target.value))}>
              {diag.curves.map((c,i) => <option key={c.label} value={i}>{c.label}</option>)}
            </select>
          </label>
          <svg viewBox="-15 -6 124 120" role="img" aria-label={t("ui.flow.axes")}>
            <path d="M0 0V100H100" fill="none" stroke="currentColor" strokeWidth=".6"/>
            <path d="M0 100L100 0" stroke="currentColor" opacity=".5" strokeDasharray="3"/>
            <polyline points={curve.points.map(([x,y]) => x*100+","+(100-y*100)).join(" ")}
              fill="none" stroke="var(--accent)" strokeWidth="1.7"/>
            <g fill="currentColor" fontSize="6"><text x="-7" y="107">0</text><text x="-7" y="3">1</text>
              <text x="98" y="107">1</text><text x="44" y="110">FPR</text><text x="-14" y="48">TPR</text></g>
          </svg>
          <p className="help">{t("ui.flow.axes")}</p>
        </div>
      </div>
    </>}
    <details><summary>{t("ui.guide.technical")}</summary>
      <p>MLflow · {model.run || t("ui.ml.offline")}</p>
      <p>{model.columns.join(", ")}</p>
    </details>
  </>;
}
