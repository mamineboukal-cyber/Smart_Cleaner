"""Train and reload local models. Only this server writes model artifacts."""
import json
from dataclasses import replace
from pathlib import Path
import time
import uuid
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import HTTPException
from pydantic import BaseModel, Field
from sklearn.metrics import fbeta_score, mean_squared_error
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from app import balancing, evaluation, experiments, features, tracking

ROOT = Path(__file__).resolve().parents[2] / "data" / "models"


class Derived(BaseModel):
    name: str = Field(min_length=1, max_length=80)
    left: str
    operation: Literal["+", "-", "*", "/"]
    right: str


class Predict(BaseModel):
    model_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    rows: list[dict[str, str | float | int | bool | None]] = Field(min_length=1, max_length=1000)


def engineer(frame, formulas):
    result = frame.copy()
    for spec in formulas:
        a = pd.to_numeric(frame[spec.left], errors="coerce")
        b = pd.to_numeric(frame[spec.right], errors="coerce")
        operations = {"+": a.add, "-": a.sub, "*": a.mul, "/": a.div}
        result[spec.name] = operations[spec.operation](b).replace([np.inf, -np.inf], np.nan)
    return result


def prepare_session(s, req, *, export=False):
    types, choices = dict(s.types), dict(req.choices)
    numeric = {c for c in s.types if c != s.target and pd.api.types.is_numeric_dtype(s.split.train[c])}
    for spec in req.derived:
        if not spec.name.strip() or spec.name in types or not {spec.left, spec.right} <= numeric:
            raise ValueError("Use a unique feature name and two numeric predictors.")
        types[spec.name] = "numeric"
        choices[spec.name] = {"missing": "median"}
    split = replace(s.split, train=engineer(s.split.train, req.derived),
                    test=engineer(s.split.test, req.derived) if export and req.derived else s.split.test)
    return replace(s, types=types, split=split), req.model_copy(update={"choices": choices})


def candidates(req, classification):
    for name in dict.fromkeys(req.models):
        if (classification and name == "linear") or (not classification and name in ("logistic", "bayes")):
            raise ValueError("Choose an algorithm compatible with your prediction task.")
        params = {
            "tree": {"max_depth": req.depth}, "forest": {"max_depth": req.depth, "n_estimators": req.trees},
            "knn": {"n_neighbors": req.neighbors}, "linear": {"fit_intercept": req.intercept},
            "logistic": {"C": req.regularization},
            "svm": {"C": req.regularization}, "bayes": {"var_smoothing": 1e-9},
            "ada": {"n_estimators": req.trees, "learning_rate": 1.0},
            "extra": {"max_depth": req.depth, "n_estimators": req.trees},
            "xgb": {"max_depth": req.depth, "n_estimators": req.trees},
            "gradient": {"max_depth": req.depth or 3, "n_estimators": req.trees},
        }[name]
        yield name, params
        if req.tune:
            if "max_depth" in params:
                yield name, dict(params, max_depth=3 if params["max_depth"] != 3 else 8)
            elif name == "ada":
                yield name, dict(params, learning_rate=0.3)
            elif name == "bayes":
                yield name, dict(var_smoothing=1e-7)
            elif name == "knn":
                yield name, dict(n_neighbors=3 if req.neighbors != 3 else 5)
            elif name in ("logistic", "svm"):
                yield name, dict(C=0.1 if req.regularization != 0.1 else 1.0)
            else:
                yield name, dict(fit_intercept=not req.intercept)


def fit_candidate(req, name, params, x, y, classification):
    model = experiments.estimator(name, classification, req)
    if name == "logistic" and "alpha" in model.get_params():
        params = {"alpha": 1 / params["C"]}
    model.set_params(**params)
    if name in ("linear", "knn", "logistic", "svm"):
        model = make_pipeline(StandardScaler(), model)
    if name == "svm" and classification:
        from sklearn.calibration import CalibratedClassifierCV
        if y.value_counts().min() < 2:
            raise ValueError("SVM calibration needs two examples per class in every training fold.")
        model = CalibratedClassifierCV(model, cv=min(3, int(y.value_counts().min())))
    if name == "xgb" and classification:
        from sklearn.preprocessing import LabelEncoder
        encoder = LabelEncoder().fit(y)
        model.fit(x.to_numpy(), encoder.transform(y))
        return EncodedClassifier(model, encoder)
    return model.fit(x.to_numpy(), y)


class EncodedClassifier:
    """Keep XGBoost's integer codes internal to the fitted estimator."""
    def __init__(self, estimator, encoder):
        self.estimator = estimator
        self.encoder = encoder
        self.classes_ = encoder.classes_

    def predict(self, x):
        return self.encoder.inverse_transform(self.estimator.predict(x).astype(int))

    def predict_proba(self, x):
        return self.estimator.predict_proba(x)


def transform(s, req, part):
    result, _ = features.prepare(s, req, part)
    features.select(result, s.target, part.task, req.method, req.k)
    x = features.matrix(result.train.drop(columns=s.target))
    y = result.train[s.target]
    if part.task == "classification":
        y = y.astype(str)
        if y.nunique() != s.split.train[s.target].nunique():
            raise ValueError("A class disappeared after cleaning. Change row removal settings.")
    else:
        y = y.astype(float)
    return result, x, y


def numeric_hints(frame, inputs):
    result = {}
    for name, kind in inputs.items():
        if kind != "number":
            continue
        values = pd.to_numeric(frame[name], errors="coerce").dropna().astype(float)
        values = values[np.isfinite(values)]
        if len(values):
            result[name] = dict(low=float(values.min()), high=float(values.max()),
                                example=float(values.median()), integer=bool((values % 1 == 0).all()))
    return result


def validation_score(metric, truth, pred, positive):
    if metric == "RMSE":
        return float(np.sqrt(mean_squared_error(truth, pred)))
    options = dict(pos_label=positive) if metric == "F2" else dict(average="macro")
    return float(fbeta_score(truth, pred, beta=2, zero_division=0, **options))


def register(info, bundle):
    ROOT.mkdir(parents=True, exist_ok=True)
    key = info["id"]
    joblib.dump(bundle, ROOT / (key + ".joblib"), compress=3)
    temp = ROOT / (key + ".tmp")
    temp.write_text(json.dumps(info, allow_nan=False), encoding="utf8")
    temp.replace(ROOT / (key + ".json"))


def list_models():
    if not ROOT.exists():
        return []
    rows = [json.loads(p.read_text(encoding="utf8")) for p in ROOT.glob("*.json")
            if p.with_suffix(".joblib").is_file()]
    return sorted(rows, key=lambda r: r["time"], reverse=True)


def train(s, req):
    if not s.target:
        raise ValueError("Select a supervised target.")
    s, req = prepare_session(s, req)
    frame = s.split.train
    cls = s.split.task == "classification"
    if not cls and req.balancing != "none":
        raise ValueError("Class balancing is available for classification only.")
    labels = frame[s.target].astype(str) if cls else frame[s.target].astype(float)
    binary = cls and labels.nunique() == 2
    if cls and (labels.nunique() < 2 or binary and req.positive not in set(labels)):
        raise ValueError("Check target classes and select the positive class.")
    count = min(req.folds, int(labels.value_counts().min()) if cls else len(frame))
    if count < 2:
        raise ValueError("Insufficient observations for cross-validation.")
    splitter = (StratifiedKFold if cls else KFold)(count, shuffle=True, random_state=42)
    metric = ("F2" if binary else "Macro F2") if cls else "RMSE"
    classes = sorted(labels.unique().tolist()) if cls else []
    trials = [dict(model=m, params=p, scores=[], predictions=[], probabilities=[])
              for m, p in candidates(req, cls)]
    truths = []
    baseline = []
    with threadpool_limits(limits=1):
        for fit, val in splitter.split(frame, labels):
            part = replace(s.split, train=frame.iloc[fit], test=frame.iloc[val])
            r, x, y = transform(s, req, part)
            vx = features.matrix(r.test[x.columns]).to_numpy()
            truth = labels.iloc[val]
            truths.append(truth.to_numpy())
            constant = y.mode().iloc[0] if cls else y.mean()
            baseline.append(validation_score(metric, truth, [constant] * len(val), req.positive))
            x, y = balancing.resample(req.balancing, r, x, y)
            for row in trials:
                if row["model"] == "knn" and row["params"]["n_neighbors"] > len(x):
                    raise ValueError("Reduce the neighbor count for this dataset.")
                model = fit_candidate(req, row["model"], row["params"], x, y, cls)
                pred = model.predict(vx)
                row["predictions"].append(pred)
                if cls:
                    row["probabilities"].append(model.predict_proba(vx))
                row["scores"].append(validation_score(metric, truth, pred, req.positive))
        for row in trials:
            row["score"] = float(np.mean(row["scores"]))
            row["std"] = float(np.std(row["scores"]))
            probs = row.pop("probabilities")
            row["evaluation"] = evaluation.summarize(
                np.concatenate(truths), np.concatenate(row.pop("predictions")),
                np.vstack(probs) if cls else None, classes, req.positive)
        trials.sort(key=lambda row: row["score"], reverse=cls)
        best = trials[0]
        r, x, y = transform(s, req, features.training_split(s))
        original_count = len(x)
        x, y = balancing.resample(req.balancing, r, x, y)
        model = fit_candidate(req, best["model"], best["params"], x, y, cls)

    used = {r.sources[c] for c in x.columns}
    pipes = {c: p for c, p in r.pipelines.items() if c in used}
    formulas = [f for f in req.derived if f.name in used]
    for f in formulas:
        used.update([f.left, f.right])
    inputs = {c: ("number" if pd.api.types.is_numeric_dtype(frame[c]) else "text")
              for c in s.raw.columns if c in used}
    info = dict(id=uuid.uuid4().hex, time=time.time(), dataset=s.dataset, target=s.target,
                task=s.split.task, model=best["model"], score=best["score"], metric=metric,
                folds=count, inputs=inputs, trials=trials, columns=x.columns.tolist(),
                baseline=float(np.mean(baseline)),
                synthetic_rows=len(x) - original_count,
                config=req.model_dump(exclude={"session_id", "revision"}))
    info["run"] = tracking.save_training(info)
    register(info, dict(inputs=inputs, pipes=pipes, formulas=formulas, columns=x.columns.tolist(),
                        model=model, hints=numeric_hints(frame.loc[r.train.index], inputs)))
    return info


def load_bundle(model_id):
    path = ROOT / (model_id + ".joblib")
    if not path.is_file() or not path.with_suffix(".json").is_file():
        raise HTTPException(404, "Unknown saved model.")
    # Server-generated IDs only. Never deserialize a file supplied by the client.
    return joblib.load(path)


def input_options(model_id):
    """Read the fitted encoders, including those in models saved before the UI update."""
    return encoder_options(load_bundle(model_id))


def encoder_options(bundle):
    options = {}
    for name in bundle["inputs"]:
        pipe = bundle["pipes"].get(name)
        if pipe is None:
            continue
        enc = pipe.params.get("encoding", {})
        labels = enc.get("categories", enc.get("frequencies", {}).keys())
        if 0 < len(labels) <= 200:
            options[name] = [v.item() if isinstance(v, np.generic) else v for v in labels]
    return options


def predict(req):
    bundle = load_bundle(req.model_id)
    inputs = bundle["inputs"]
    for i, row in enumerate(req.rows, 1):
        if set(row) != set(inputs):
            raise ValueError(f"Row {i} must contain exactly these fields: " + ", ".join(inputs))
    raw = pd.DataFrame(req.rows)
    for field, kind in inputs.items():
        if kind == "number":
            raw[field] = pd.to_numeric(raw[field], errors="raise")
    frame = engineer(raw, bundle["formulas"])
    parts = [p.transform(frame, False) for p in bundle["pipes"].values()]
    x = features.matrix(pd.concat(parts, axis=1)[bundle["columns"]]).to_numpy()
    model = bundle["model"]
    response = {"predictions": model.predict(x).tolist()}
    if hasattr(model, "predict_proba"):
        response.update(classes=model.classes_.tolist(), probabilities=model.predict_proba(x).tolist())
    return response
