import json

import numpy as np

from app import engine
from app.engine import run_rules
from app.split import prepare_and_split
from app.types import infer_types


def _run(df):
    return run_rules(prepare_and_split(df, "supervised", "target"), infer_types(df), "target")


def test_mixed_df_findings(mixed_df):
    findings, stats = _run(mixed_df)
    rules_by_col = {(f.column, f.rule) for f in findings}
    assert ("const_col", "constant") in rules_by_col and ("id_col", "id_like") in rules_by_col
    assert ("num", "missing") in rules_by_col and ("cat", "encoding") in rules_by_col
    assert ("target", "imbalance") in rules_by_col
    assert all(f.column != "target" or f.rule == "imbalance" for f in findings)
    assert "target" not in stats and stats["num"]["count"] == 160   # train rows only


def test_rule_order_per_column(mixed_df):
    findings, _ = _run(mixed_df)
    order = [f.rule for f in findings if f.column == "num"]
    assert order == sorted(order, key=engine.COLUMN_RULE_ORDER.index)


def test_all_missing_column_does_not_crash(mixed_df):
    df = mixed_df.assign(empty=np.nan)
    findings, _ = _run(df)
    f = next(f for f in findings if f.column == "empty" and f.rule == "missing")
    assert f.recommendation == "drop_column"
    json.dumps([f.to_dict() for f in findings], allow_nan=False)


def test_rule_exception_becomes_analysis_failed(monkeypatch, mixed_df):
    monkeypatch.setattr(engine, "check_skewness", lambda s, c: 1 / 0)
    findings, _ = _run(mixed_df)
    failed = [f for f in findings if f.rule == "analysis_failed"]
    assert failed and all(f.severity == "error" and f.recommendation == "none" for f in failed)
    assert "division by zero" in failed[0].reason
    assert any(f.rule == "encoding" for f in findings)   # the rest still ran


def test_unsupervised_has_no_imbalance(mixed_df):
    split = prepare_and_split(mixed_df, "unsupervised", None)
    findings, stats = run_rules(split, infer_types(mixed_df), None)
    assert not any(f.rule == "imbalance" for f in findings) and "target" in stats


def test_no_encoding_or_scaling_for_columns_recommended_for_drop(mixed_df):
    df = mixed_df.assign(sym_copy=mixed_df["sym"] * 2)   # dropped by the correlation rule
    findings, _ = _run(df)
    rules = {(f.column, f.rule) for f in findings}
    assert ("id_col", "id_like") in rules and ("id_col", "scaling") not in rules
    assert ("const_col", "constant") in rules and ("const_col", "encoding") not in rules
    assert ("sym_copy", "correlation") in rules and ("sym_copy", "scaling") not in rules
    assert ("sym", "scaling") in rules and ("cat", "encoding") in rules   # kept columns unchanged


def test_letter_prefixed_id_column_is_id_like(mixed_df):
    df = mixed_df.assign(tx_id=[f"T{i}" for i in range(len(mixed_df))])
    findings, _ = _run(df)
    f = next(f for f in findings if f.column == "tx_id" and f.rule in ("id_like", "datetime"))
    assert (f.rule, f.recommendation) == ("id_like", "drop_column")


def test_indicator_finding_follows_missing_and_skipped_for_dropped_columns(mixed_df):
    df = mixed_df.copy()
    df.loc[:30, "const_col"] = None       # constant (recommended for dropping) with missing values
    split = prepare_and_split(df, "supervised", "target")
    findings, _ = run_rules(split, infer_types(df), "target")
    rules = {(f.column, f.rule) for f in findings}
    assert ("num", "missing_indicator") in rules
    assert ("const_col", "missing") in rules and ("const_col", "missing_indicator") not in rules
    num_rules = [f.rule for f in findings if f.column == "num"]
    assert num_rules.index("missing_indicator") == num_rules.index("missing") + 1
