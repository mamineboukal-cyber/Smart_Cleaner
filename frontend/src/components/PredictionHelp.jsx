import { useLabels } from "../LabelsContext.jsx";
import { pretty, unit } from "../predictionFields.js";

const format = n => n.toLocaleString(undefined, {maximumFractionDigits:4});

export function Performance({ model }) {
  const t = useLabels();
  const regression = model.metric === "RMSE";
  const reference = model.baseline;
  const hasBaseline = Number.isFinite(reference);
  const diff = (model.score - reference) * (regression ? -1 : 1);
  const suffix = regression ? unit(model.target) : "";
  const display = n => [format(n), suffix].filter(Boolean).join(" ");
  return <div className="performance">
    <article>
      <span>{t("ui.guide.target")}</span>
      <strong>{pretty(model.target)}</strong>
      <p>{t("ui.train."+model.model)} · {model.folds} {t("ui.ml.folds")}</p>
    </article>
    <article>
      <span>{model.metric}</span>
      <strong>{display(model.score)}</strong>
      <p>{t(regression ? "ui.guide.rmse" : "ui.guide.f2")}</p>
    </article>
    <article>
      <span>{t(regression ? "ui.guide.mean" : "ui.guide.majority")}</span>
      <strong>{hasBaseline ? display(reference) : "—"}</strong>
      <p>{!hasBaseline ? t("ui.guide.legacy") : diff === 0 ? t("ui.guide.equal") :
        t(diff > 0 ? "ui.guide.better" : "ui.guide.worse", {value:display(Math.abs(diff))})}</p>
    </article>
  </div>;
}
