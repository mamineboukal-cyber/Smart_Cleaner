import { expect, test } from "vitest";
import { renderToStaticMarkup } from "react-dom/server";
import { chatPayload, summaryFor, comparable, mergeRuns } from "./insights.js";
import { PredictionField } from "./tabs/TrainingTab.jsx";
import RunComparison from "./components/RunComparison.jsx";

const config = { dataset:"current", task:"classification", classes:["0","1"], target:"churn" };
const first = { id:"abc123", model:"forest", method:"Training", target:"churn", time:100, folds:5,
  features:["x"], positive:"1", metric:"F2", score:.8 };
const second = {...first, id:"abc124", time:200, score:.5, model:"tree"};

test("optional summary excludes row contents, label values, IDs and previous private replies", () => {
  const summary = summaryFor({dataset:{...config,n_train:20}, columns:[
    { name:"plan", type:"categorical", stats:{ missing_pct:5, n_unique:3, top:"secret" }, chart:{labels:["secret"]} }
  ]}, [first]);
  expect(summary).not.toContain("secret");
  expect(summary).not.toContain(first.id);
  expect(JSON.parse(summary).validation_results[0].score).toBe(.8);
  const history = [{role:"assistant",content:"sensitive",privateContext:true},{role:"user",content:"Explain"}];
  expect(chatPayload(history,"")).toEqual([history[1]]);
  expect(chatPayload(history,summary)[0].content).toContain(summary);
  expect(JSON.stringify(chatPayload(history,summary))).not.toContain("sensitive");
});

test("merge, deduplicate and compare only matching targets and data", () => {
  const runs = mergeRuns(config, [first,second,{...first,id:"other",target:"wrong"}],
    [{...first,dataset:"current"},{...first,id:"another",dataset:"unrelated"}]);
  expect(runs.map(r => r.id)).toEqual([second.id, first.id]);
  expect(comparable(first,second)).toBe(true);
  expect(comparable(first,{...second,positive:"0"})).toBe(false);
  expect(comparable(first,{...second,folds:3})).toBe(false);
  const html = renderToStaticMarkup(<RunComparison runs={runs}/>);
  expect(html).toContain("0.8000");
  expect(html).toContain("0.5000");
  expect(html).toContain("ui.dash.delta");
});

test("categorical fields use training options including numeric zero", () => {
  const html = renderToStaticMarkup(<PredictionField name="plan" type="text" index={0} options={["Basic","Plus","Pro",0]}/>);
  expect(html).toContain("<select");
  expect(html).toContain("Plus");
  expect(html).toContain(">0</option>");
});
