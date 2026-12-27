import { expect, test } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { Reply } from "./components/GroqChat.jsx";
import { Performance } from "./components/PredictionHelp.jsx";
import { pretty, unit, formValues } from "./predictionFields.js";
import TrainingTab, { PredictionField } from "./tabs/TrainingTab.jsx";

test("only classification offers balancing, off by default", () => {
  const render = task => renderToStaticMarkup(<TrainingTab state={{config:{task, classes:[], predictors:[]}}} />);
  const html = render("classification");
  expect(html).toContain('name="balancing"');
  expect(html).toMatch(/<option value="none" selected/);
  expect(html).toContain('value="smote"');
  expect(html).toContain('value="smotenc"');
  expect(render("regression")).not.toContain('name="balancing"');
});

test("chat displays Markdown tables and code without external images or raw HTML", () => {
  const text = "| Input | Value |\n| --- | --- |\n| **Age** | 25 |\n\n```json\n{}\n```\n\n![x](https://example.org)\n\n<script>bad()</script>";
  const html = renderToStaticMarkup(<Reply text={text} />);
  expect(html).toContain("<table>");
  expect(html).toContain("<strong>Age</strong>");
  expect(html).toContain("<pre>");
  expect(html).not.toContain("<script");
  expect(html).not.toContain("<img");
});

test("prediction fields show a friendly label, training limits and known units", () => {
  expect(pretty("montant_mensuel_dh")).toBe("Montant mensuel");
  expect(unit("montant_mensuel_dh")).toBe("DH");
  expect(unit("age")).toBe("");
  const html = renderToStaticMarkup(<PredictionField name="cost_usd" type="number" hint={{low:1, high:90, example:30}} />);
  expect(html).toContain("USD");
  expect(html).toContain("90");
});

test("only valid categories are mapped to a form index", () => {
  const model = {inputs:{plan:"text", count:"number"}};
  const options = new Map([["plan",["Basic","Pro"]]]);
  expect(formValues(model,options,{plan:"Pro",count:0})).toEqual(["1","0"]);
  expect(() => formValues(model,options,{plan:"Other"})).toThrow();
});

test("RMSE and F2 compare against their baselines in opposite directions", () => {
  const model = {metric:"RMSE",score:0.25,baseline:0.5};
  expect(renderToStaticMarkup(<Performance model={model}/>)).toContain("ui.guide.better");
  expect(renderToStaticMarkup(<Performance model={{...model,metric:"F2"}}/>)).toContain("ui.guide.worse");
  expect(renderToStaticMarkup(<Performance model={{...model,baseline:null}}/>)).toContain("ui.guide.legacy");
});
