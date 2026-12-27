"""FastAPI routes. Run with: .venv/Scripts/python -m uvicorn app.main:app --reload

Flow: /upload -> /configure (dedupe, split, findings on train) -> /eda, /findings
-> /preview (per column) -> /apply -> /export (zip).
"""

import uuid
from dataclasses import replace
import hashlib
import pandas as pd
from copy import copy
from typing import Literal
from pydantic import Field
from fastapi.responses import JSONResponse
from app import features, experiments, tracking, pearson, training

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

from app import session as store
from app.baseline import baseline_auc, learnability_warnings
from app.engine import run_rules
from app.i18n import t, ui_labels
from app.io import read_table
from app.preview import preview_column
from app.profiling import chart_data, column_stats, correlation_matrix
from app.report import build_report, build_zip
from app.split import prepare_and_split
from app.transforms import apply_all
from app.types import apply_type_overrides, date_formats, infer_types, repair_excel_swapped_dates

COLUMN_TYPES = ("numeric", "categorical", "datetime")

app = FastAPI(title="Smart Cleaner")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)


class ConfigureRequest(BaseModel):
    session_id: str
    mode: Literal["supervised", "unsupervised"]
    target: str | None = None
    task: Literal["classification","regression"] | None = None
    type_overrides: dict[str, str] = {}


class PreviewRequest(BaseModel):
    revision: str = ""
    session_id: str
    column: str
    choices: dict[str, str] = {}


class ApplyRequest(BaseModel):
    derived: list[training.Derived] = Field(default_factory=list, max_length=12)
    revision: str = ""
    method: Literal["all","filter","wrapper","embedded","pearson"] = "all"
    k: int | None = Field(None, ge=1)
    session_id: str
    choices: dict[str, dict[str, str]] = {}


class RunRequest(ApplyRequest):
    models: list[Literal["linear","logistic","tree","forest","knn","xgb"]] = Field(min_length=1,max_length=5)
    folds: int = Field(5,ge=2,le=10)
    positive: str | None = None
    neighbors: int = Field(5,ge=1)
    depth: int | None = Field(None,ge=1,le=32)
    trees: int = Field(100,ge=1,le=1000)


@app.exception_handler(ValueError)
async def invalid(request, exc):
    return JSONResponse(status_code=400,content={"detail": str(exc)})


def _configured(sid: str, revision="") -> store.Session:
    s = store.get(sid)
    if revision and revision != s.revision:
        raise HTTPException(409, "Configuration changed. Refresh the analysis.")
    if s.split is None:
        raise HTTPException(status_code=409, detail=t("error.not_configured"))
    return s


def _dataset_summary(s: store.Session) -> dict:
    sp = s.split
    return {
        "task": sp.task,
        "predictors": [c for c in sp.train if c != s.target and pd.api.types.is_numeric_dtype(sp.train[c])],
        "classes": sorted(sp.train[s.target].astype(str).unique().tolist()) if sp.task == "classification" else [],
        "stratified": sp.stratified,
        "n_train": len(sp.train),
        "n_test": len(sp.test),
        "n_duplicates": sp.n_duplicates,
        "n_target_missing": sp.n_target_missing,
        "warnings": sp.warnings,
        "baseline_auc": s.baseline_auc,
    }


def _mixed_dates_warning(s: store.Session, col: str) -> str:
    """What formats were found in a date column, and how they were resolved."""
    mix = s.date_mixes[col]
    found = ", ".join(f"{n} {t(f'format.date.{fmt}')}" for fmt, n in mix.items())
    if col in s.repairs:
        resolution = t("warning.mixed_dates.repaired", count=s.repairs[col])
    else:
        order = "mdy" if "mdy" in mix else "dmy"
        resolution = t("warning.mixed_dates.parsed", order=t(f"warning.mixed_dates.order.{order}"))
    return t("warning.mixed_date_formats", column=col, found=found, resolution=resolution)


@app.get("/labels")
def labels() -> dict:
    return ui_labels()


@app.post("/upload")
async def upload(file: UploadFile = File(...), sheet: str | None = Form(None)) -> dict:
    content = await file.read()
    filename = file.filename or "upload.csv"
    try:
        df, sheets = read_table(content, filename, sheet)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    df.columns = [str(c) for c in df.columns]
    if df.empty or df.shape[1] == 0:
        raise HTTPException(status_code=400, detail=t("error.empty_file"))
    # Parsing, like type inference: a per-cell format fix, not a statistic, so it runs before the split.
    # Formats are counted on the file as uploaded, before the repair, to report what was found.
    mixes = {c: f for c in df.columns if len(f := date_formats(df[c])) > 1}
    df, repairs = repair_excel_swapped_dates(df)
    types = infer_types(df)
    chosen_sheet = (sheet or sheets[0]) if sheets else None
    sid = store.create(store.Session(raw=df, filename=filename, sheet=chosen_sheet, sheets=sheets,
                                     types=dict(types), inferred_types=types, repairs=repairs,
                                     date_mixes=mixes))
    return {"session_id": sid, "filename": filename, "sheets": sheets, "sheet": chosen_sheet,
            "columns": list(df.columns), "types": types, "n_rows": len(df), "repairs": repairs}


@app.post("/configure")
def configure(req: ConfigureRequest) -> dict:
    s = store.get(req.session_id)
    if req.mode == "supervised" and req.target not in s.raw.columns:
        raise HTTPException(status_code=400, detail=t("error.invalid_target"))
    bad = {v for v in req.type_overrides.values() if v not in COLUMN_TYPES}
    if bad:
        raise HTTPException(status_code=400, detail=t("error.invalid_type", type=", ".join(sorted(bad))))
    target = req.target if req.mode == "supervised" else None

    if target and req.task == "regression" and not pd.api.types.is_numeric_dtype(s.raw[target]):
        raise ValueError("Regression requires a numeric target.")
    s = copy(s)
    s.types = apply_type_overrides(s.inferred_types, req.type_overrides)
    s.mode, s.target = req.mode, target
    s.split = prepare_and_split(s.raw, req.mode, target, override=req.task)
    s.revision = uuid.uuid4().hex
    s.dataset = hashlib.sha256(str(s.raw.columns.tolist()).encode()+pd.util.hash_pandas_object(s.raw).values.tobytes()).hexdigest()
    s.pearson_recipe = {}
    s.job, s.events, s.selection, s.download = {}, [], {}, ""
    # Shown in the EDA banner and the report's Dataset sheet, with the split warnings.
    s.split.warnings[:0] = [_mixed_dates_warning(s, col) for col in s.date_mixes
                            if s.types.get(col) == "datetime" or col in s.repairs]
    s.findings, s.stats = run_rules(s.split, s.types, target)
    # Learnability: cross-validated on train only; a warning, never an error.
    s.baseline_auc = baseline_auc(s.split, s.types, target)
    s.split.warnings += learnability_warnings(s.split, target, s.baseline_auc)
    s.result, s.choices = None, {}
    store.SESSIONS[req.session_id] = s
    return {**_dataset_summary(s), "revision": s.revision, "dataset": s.dataset, "target": target}


@app.get("/eda")
def eda(session_id: str) -> dict:
    s = _configured(session_id)
    train = s.split.train
    columns = []
    for col in train.columns:
        typ = s.types[col]
        stats = s.stats.get(col) or column_stats(train[col], typ)   # target: computed here
        columns.append({"name": col, "type": typ, "is_target": col == s.target,
                        "stats": stats, "chart": chart_data(train[col], typ)})
    numeric = [c for c in train.columns if s.types[c] == "numeric" and c != s.target]
    return {"catalog": features.catalog(s), "columns": columns, "correlation": correlation_matrix(train, numeric),
            "dataset": _dataset_summary(s)}


@app.get("/findings")
def findings(session_id: str) -> dict:
    s = _configured(session_id)
    return {"findings": [f.to_dict() for f in s.findings]}


@app.post("/preview")
def preview(req: PreviewRequest) -> dict:
    s = _configured(req.session_id)
    if req.column not in s.split.train.columns or req.column == s.target:
        raise HTTPException(status_code=400, detail=t("error.unknown_column", column=req.column))
    return preview_column(s.split.train, req.column, s.types[req.column], features.resolve(s, req.column, req.choices))


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(min_length=1, max_length=12)


@app.post("/chat")
def chat(req: ChatRequest):
    return features.chat([msg.model_dump() for msg in req.messages])


@app.post("/advice")
def advice(req: PreviewRequest):
    return features.advise(_configured(req.session_id,req.revision),req.column,req.choices)


@app.post("/selection")
def selection(req: ApplyRequest):
    s = _configured(req.session_id,req.revision)
    if not s.target:
        raise ValueError("Choose a target first.")
    s, req = training.prepare_session(s, req)
    r,_ = features.prepare(s,req,features.training_split(s))
    return features.select(r,s.target,s.split.task,req.method,req.k)


class PearsonRequest(BaseModel):
    derived: list[training.Derived] = Field(default_factory=list, max_length=12)
    session_id: str
    revision: str
    positive: str | None = None
    folds: int = Field(5, ge=2, le=10)
    choices: dict[str, dict[str, str]] = {}


@app.post("/pearson")
def pearson_search(req: PearsonRequest):
    s = _configured(req.session_id, req.revision)
    if not s.target:
        raise ValueError("Choose a supervised target.")
    dropped, orders = [], {}
    for col, opts in req.choices.items():
        if col == s.target or col not in s.types:
            continue
        if "drop_column" in opts.values():
            dropped.append(col)
        elif opts.get("encoding") == "ordinal":
            orders[col] = list(map(str, features.resolve(s, col, opts)["_order"]))
    prepared, settings = training.prepare_session(s, req)

    def clean(fit, val):
        return features.prepare(prepared, settings, replace(prepared.split, train=fit, test=val))[0]

    train = prepared.split.train.drop(columns=dropped)
    categorical = [c for c in train if prepared.types[c] == "categorical"]
    use_pipeline = "choices" in req.model_fields_set or bool(req.derived)
    result = pearson.run(train, s.target, req.positive, req.folds, orders, categorical, s.split.task,
                         prepare=clean if use_pipeline else None)
    result["id"] = uuid.uuid4().hex
    result["run"] = tracking.save_pearson(s, result, req.positive, dropped, orders)
    s.pearson_recipe = dict(id=result["id"], model=result["winner"], categorical=categorical,
                            features=result["best"][result["winner"]]["features"], orders=orders,
                            settings=req if use_pipeline else None)
    s.events.append(result["log"])
    return result


class TrainingRequest(RunRequest):
    balancing: Literal["none", "smote", "smotenc"] = "none"
    revision: str = Field(min_length=1)
    models: list[Literal["linear", "logistic", "tree", "forest", "knn", "xgb", "svm",
                         "bayes", "gradient", "ada", "extra"]] = Field(min_length=1, max_length=10)
    tune: bool = True
    intercept: bool = True
    regularization: float = Field(1.0, gt=0, le=10000)


@app.post("/train")
def train(req: TrainingRequest):
    return training.train(_configured(req.session_id, req.revision), req)


@app.get("/models")
def models():
    return training.list_models()


def checked_model(model_id: str):
    if len(model_id) != 32 or any(c not in "0123456789abcdef" for c in model_id):
        raise HTTPException(404, "Unknown saved model.")
    return model_id


@app.get("/models/{model_id}/options")
def model_options(model_id: str):
    return training.input_options(checked_model(model_id))


@app.get("/models/{model_id}/guide")
def model_guide(model_id: str):
    from app.guidance import guide
    return guide(checked_model(model_id))


@app.post("/models/{model_id}/example")
def model_example(model_id: str):
    from app.guidance import example
    return example(checked_model(model_id))


@app.post("/predict")
def predict(req: training.Predict):
    return training.predict(req)


@app.post("/compare")
def compare(req: RunRequest):
    return experiments.start(_configured(req.session_id,req.revision),req)


@app.get("/comparison")
def comparison(session_id: str, revision: str):
    return dict(_configured(session_id,revision).job)


@app.get("/history")
def history(session_id: str):
    return tracking.history(_configured(session_id))


@app.get("/log")
def log(session_id: str):
    return Response("\n".join(_configured(session_id).events)+"\n",media_type="text/plain",
                    headers={"Content-Disposition":"attachment; filename=log.txt"})


class ExportRequest(ApplyRequest):
    comparison_id: str | None = None
    subset: list[str] | None = Field(None, min_length=1)


@app.post("/apply")
def apply(req: ExportRequest) -> dict:
    s = _configured(req.session_id, req.revision)
    extra = {}
    if req.comparison_id or req.subset:
        recipe = s.pearson_recipe
        if (not recipe or req.comparison_id != recipe["id"]
                or req.subset != recipe["features"] or req.method != "all"):
            raise HTTPException(409, "Selection changed. Select the latest comparison again.")
        if recipe.get("settings"):
            prepared, settings = training.prepare_session(s, recipe["settings"], export=True)
            r, choices = features.prepare(prepared, settings, prepared.split)
            features.select(r, s.target, s.split.task, "pearson", len(req.subset))
        else:
            r = pearson.export_inputs(s.split, s.target, recipe)
            choices = {c: {"_order": recipe["orders"][c]} for c in req.subset if c in recipe["orders"]}
        extra["Pearson"] = [dict(source=c, output=k, model=recipe["model"]) for k,c in r.sources.items() if k in r.train]
    else:
        prepared, settings = training.prepare_session(s, req, export=True)
        r, choices = features.prepare(prepared, settings, prepared.split)
    if req.method != "all":
        if not s.target:
            raise ValueError("Select a target first.")
        rows = features.select(r, s.target, s.split.task, req.method, req.k)
        extra["Selection"] = [dict(method=req.method, **item) for item in rows]
    orders = [dict(column=c, code=i, label=str(v)) for c,opt in choices.items()
              for i,v in enumerate(opt.get("_order", []))]
    if orders:
        extra["Ordinal"] = orders
    s.selection, s.result, s.choices = extra, r, choices
    s.download = uuid.uuid4().hex
    n_out = r.train.shape[1] - (1 if s.target is not None else 0)
    return {"download": s.download, "n_train": len(r.train), "n_test": len(r.test), "n_columns_out": n_out,
            "rows_dropped_train": r.rows_dropped_train, "applied": r.applied,
            "constant_dropped": r.constant_dropped,
            # Scaling recommendation recomputed after each column's earlier steps (as in the report).
            "scaling": {c: f.to_dict() for c, f in r.scaling_findings.items()}}


@app.get("/export")
def export(session_id: str, token: str = '') -> Response:
    s = _configured(session_id)
    if s.result is None or (token and token != s.download):
        raise HTTPException(status_code=409, detail=t("error.not_applied"))
    meta = {"extra": s.selection, "filename": s.filename, "mode": s.mode, "target": s.target, "sheet": s.sheet,
            "baseline_auc": s.baseline_auc}
    report = build_report(meta, s.split, s.stats, s.types, s.findings, s.result)
    return Response(
        content=build_zip(s.result, report, s.events),
        media_type="application/zip",
        headers={"Content-Disposition": "attachment; filename=smart_cleaner_export.zip"},
    )
