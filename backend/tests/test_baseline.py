import numpy as np
import pandas as pd

from app.baseline import AUC_MIN, MINORITY_TEST_MIN, baseline_auc, learnability_warnings
from app.split import SplitResult, prepare_and_split


def _df(signal: bool, n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    noise = rng.normal(size=n)
    y = (x + rng.normal(scale=0.5, size=n) > 0.8).astype(int) if signal else rng.integers(0, 2, n)
    return pd.DataFrame({"x": x, "noise": noise, "cat": rng.choice(["a", "b", "c"], n), "y": y})


TYPES = {"x": "numeric", "noise": "numeric", "cat": "categorical", "y": "categorical"}


def test_learnable_target_scores_high_and_gets_no_auc_warning():
    split = prepare_and_split(_df(signal=True), "supervised", "y")
    auc = baseline_auc(split, TYPES, "y")
    assert auc > 0.8
    assert not any("AUC" in w for w in learnability_warnings(split, "y", auc))


def test_unlearnable_target_warns_with_the_number():
    split = prepare_and_split(_df(signal=False, n=3000), "supervised", "y")   # large: noise AUC stays near 0.5
    auc = baseline_auc(split, TYPES, "y")
    assert auc < AUC_MIN
    [w] = [w for w in learnability_warnings(split, "y", auc) if "AUC" in w]
    assert str(auc) in w and str(AUC_MIN) in w


def test_baseline_never_reads_the_test_split():
    split = prepare_and_split(_df(signal=True), "supervised", "y")
    expected = baseline_auc(split, TYPES, "y")
    poisoned = SplitResult(split.train, pd.DataFrame({"unrelated": [1]}), split.task, split.stratified,
                           split.n_rows_raw, split.n_duplicates, split.n_target_missing)
    assert baseline_auc(poisoned, TYPES, "y") == expected   # any use of test would raise or change it


def test_baseline_is_deterministic_and_handles_missing_and_dates():
    df = _df(signal=True)
    df.loc[::10, "x"] = np.nan
    df.loc[::7, "cat"] = None
    df["when"] = pd.date_range("2025-01-01", periods=len(df)).astype(str)
    types = {**TYPES, "when": "datetime"}
    split = prepare_and_split(df, "supervised", "y")
    assert baseline_auc(split, types, "y") == baseline_auc(split, types, "y") > 0.7


def test_multiclass_target_supported():
    df = _df(signal=True)
    df["y"] = pd.cut(df["x"], [-np.inf, -0.5, 0.5, np.inf], labels=["lo", "mid", "hi"]).astype(str)
    assert baseline_auc(prepare_and_split(df, "supervised", "y"), TYPES, "y") > 0.8


def test_no_baseline_without_classification_target():
    df = _df(signal=True)
    assert baseline_auc(prepare_and_split(df, "unsupervised", None), TYPES, None) is None
    df["y"] = df["x"] * 3 + 1   # regression: AUC does not apply
    assert baseline_auc(prepare_and_split(df, "supervised", "y"), {**TYPES, "y": "numeric"}, "y") is None


def test_small_minority_in_test_warns_separately():
    df = _df(signal=True, n=500)
    df["y"] = [1] * 50 + [0] * 450              # stratified 20% test -> 10 minority rows
    split = prepare_and_split(df, "supervised", "y")
    ws = learnability_warnings(split, "y", 0.9)   # AUC fine: only the size warning
    [w] = ws
    assert "10" in w and str(MINORITY_TEST_MIN) in w and "'1'" in w


def test_enough_minority_in_test_no_warning():
    df = _df(signal=True, n=1000)
    df["y"] = [1] * 200 + [0] * 800             # 40 minority rows in test
    assert learnability_warnings(prepare_and_split(df, "supervised", "y"), "y", 0.9) == []
