import { useState } from "react";
import { useLabels } from "../LabelsContext.jsx";
import { comparable } from "../insights.js";

export default function RunComparison({ runs, offline, refresh, onTrain }) {
  const t = useLabels();
  const [selection, setSelection] = useState(["",""]);
  const a = runs.find(r => r.id === selection[0]) || runs[0];
  const b = runs.find(r => r.id === selection[1] && r !== a) || runs.find(r => r !== a);
  const pair = [a,b].filter(Boolean);
  const valid = b && comparable(a,b);
  const delta = valid ? a.score - b.score : 0;
  const name = r => t("ui.train."+r.model).startsWith("ui.") ? r.model : t("ui.train."+r.model);
  const params = r => Object.entries(r.trials?.[0]?.params || r.params || {}).map(([k,v]) => k+" = "+v).join(", ");
  return <section className="panel run-comparison">
    <div className="split-title"><h3>{t("ui.dash.runs")}</h3>
      <button className="btn" onClick={refresh}>{t("ui.train.reload")}</button></div>
    {offline && <p role="status">{t("ui.dash.offline")}</p>}
    {!a && <p className="help">{t("ui.dash.empty")}</p>}
    <div className="run-pair">
      {pair.map((r,i) => <article key={i}>
        <label>{t("ui.dash.run")} {i+1}
          <select value={r.id} onChange={e => {
            const next = [a?.id,b?.id];
            next[i] = e.target.value;
            setSelection(next);
          }}>
            {runs.filter(other => !i || other !== a).map(other =>
              <option key={other.id} value={other.id}>{name(other)} · {new Date(other.time*1000).toLocaleString()} · {other.id.slice(0,6)}</option>)}
          </select>
        </label>
        <p>{r.method} · {r.folds} {t("ui.ml.folds")} {r.metric === "F2" && r.positive != null && " · "+t("ui.ml.positive")+" "+r.positive}</p>
        <strong>{r.score.toFixed(4)}</strong> {r.metric}
        <meter aria-label={r.metric} min="0" max={r.metric === "RMSE" ? Math.max(1,...pair.map(item => item.score)) : 1} value={r.score}/>
        <p className="help">{t(r.metric === "RMSE" ? "ui.ml.lower" : "ui.ml.higher")}</p>
        {r.features.length > 0 && <details><summary>{r.features.length} {t("ui.ml.k")}</summary>{r.features.join(", ")}</details>}
        {params(r) && <details><summary>{t("ui.train.parameters")}</summary>{params(r)}</details>}
      </article>)}
    </div>
    {b && <p role="status">{valid ? t("ui.dash.delta", {metric:a.metric, delta:(delta > 0 ? "+" : "")+delta.toFixed(4)}) : t("ui.dash.different")}</p>}
    {!b && <button className="btn" onClick={onTrain}>{t("ui.train.title")}</button>}
  </section>;
}
