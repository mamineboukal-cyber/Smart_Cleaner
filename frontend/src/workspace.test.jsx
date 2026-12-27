import { expect, test } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import GroqChat from "./components/GroqChat.jsx";
import ImportTab from "./tabs/ImportTab.jsx";
import ScienceTab, { Diagnostics } from "./tabs/ScienceTab.jsx";
import TrainingTab, { Predictor } from "./tabs/TrainingTab.jsx";
import Evaluation from "./components/Evaluation.jsx";
import ExportTab from "./tabs/ExportTab.jsx";

test("training controls adapt to regression, saved predictions need no upload", () => {
  const config = { task: "regression", classes: [], predictors: ["a", "b"] };
  const html = renderToStaticMarkup(<TrainingTab state={{config}} />);
  expect(html).toContain("ui.train.linear");
  for (const name of ["extra", "gradient", "xgb", "ada", "svm"]) expect(html).toContain("ui.train."+name);
  expect(html).not.toContain("ui.train.bayes");
  expect(html).not.toContain("ui.train.derived");
  expect(html).not.toContain("ui.train.logistic");
  const model = { id: "saved", inputs: {cost: "number", city: "text"}, score: 1, trials: [] };
  const predictor = renderToStaticMarkup(<Predictor model={model} />);
  expect(predictor).toContain('type="number"');
  expect(predictor).toContain('type="text"');
  expect(predictor).toContain("ui.train.predict");
});

test("chat and import render without a dataset or API key", () => {
  const html = renderToStaticMarkup(<><ImportTab /><GroqChat /></>);
  expect(html).toContain("ui.import.demo");
  expect(html).toContain("ui.chat.ask");
  expect(html).toContain('aria-controls="groq"');
});

test("only binary tasks need a positive class", () => {
  for (const classes of [[], ["N", "Y"], ["a", "b", "c"]]) {
    const state = { choices: {}, plan:{method:"all", k:3, derived:[]},
      config: { predictors:["age"], task: classes.length ? "classification" : "regression", classes }, eda: { catalog: {} } };
    const html = renderToStaticMarkup(<ScienceTab state={state} />);
    for (const name of ["filter", "wrapper", "embedded", "pearson", "derived"]) expect(html).toContain("ui.train."+name);
    expect(html.includes("ui.ml.positive")).toBe(classes.length === 2);
    expect(html).toContain("ui.ml.run");
  }
});

test("cleaning has an apply action before export", () => {
  const html = renderToStaticMarkup(<ExportTab clean choices={{}} findings={[]} />);
  expect(html).toContain("ui.export.apply");
  expect(html).not.toContain("ui.export.download");
});

test("evaluation renders out-of-fold metrics and handles older models", () => {
  const trial = {model:"xgb", params:{}, score:0.8, scores:[0.7,0.9], evaluation:{
    classes:["a","b"], matrix:[[2,1],[1,2]], metrics:{Recall:0.667},
    curves:[{label:"b", points:[[0,0],[1,1]], area:0.5}]}};
  const model = {columns:["a"], trials:[trial], score:0.8, metric:"F2", model:"xgb"};
  const html = renderToStaticMarkup(<Evaluation model={model} />);
  expect(html).toContain("Recall");
  expect(html).toContain("ui.ml.matrix");
  expect(html).toContain("polyline");
  delete trial.evaluation;
  expect(renderToStaticMarkup(<Evaluation model={model} />)).toContain("ui.flow.legacy");
});

test("diagnostics show fold counts and classification matrix", () => {
  const row = { k: 3, mean: { KNN: 1 }, scores: { KNN: [1,1] }, matrices: { KNN: [[3,0],[0,4]] } };
  const result = { rows: [row], winner: "KNN", classes: ["no","yes"], best: { KNN: { iteration: 0, features: ["x","y","z"] } },
    metric: "F2", stability: { x: 2, y: 1, z: 2 }, folds: 2 };
  const html = renderToStaticMarkup(<Diagnostics result={result} />);
  expect(html).toContain("1/2");
  expect(html).toContain("ui.ml.matrix");
  expect(html).toContain("yes");
});
