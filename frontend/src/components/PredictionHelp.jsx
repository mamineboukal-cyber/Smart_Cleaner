import { useLabels } from "../LabelsContext.jsx";

export function pretty(name = "") {
  const words = name.replace(/([a-z])([A-Z])/g, "$1 $2").replace(/[_-]+/g, " ").trim()
    .replace(/\b(dh|mad|usd|eur|kg|km|pct)$/i, "").trim() || name;
  return words.charAt(0).toUpperCase() + words.slice(1);
}

export function unit(name = "") {
  const suffix = name.match(/_(dh|mad|usd|eur|kg|km|pct)$/i)?.[1]?.toLowerCase();
  return ({dh:"DH",mad:"MAD",usd:"USD",eur:"EUR",kg:"kg",km:"km",pct:"%"})[suffix] || "";
}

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

export function formValues(model, options, row) {
  return Object.entries(model.inputs).map(([key]) => {
    const value = row[key];
    if (!options.has(key)) return String(value);
    const index = options.get(key).indexOf(value);
    if (index < 0) throw new Error("Invalid model category");
    return String(index);
  });
}
