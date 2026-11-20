"""Can the target be learned at all? A quick baseline, run right after the split.

Leakage rule: the baseline is cross-validated on the TRAIN split only and never
reads the test split. Its preprocessing (impute, one-hot) sits inside the
sklearn Pipeline, so each fold fits it on that fold's training part only.

Classification only: ROC AUC is the score (0.5 = random guessing). The result
is a warning, never an error: the user may still want the export.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder

from app.i18n import t
from app.split import RANDOM_STATE, SplitResult

AUC_MIN = 0.55             # CV AUC below this: the features barely beat random guessing
MINORITY_TEST_MIN = 30     # fewer minority rows than this in test: test metrics are too noisy
CV_FOLDS = 5
MAX_ROWS = 20_000          # larger train splits are subsampled (stratified) to keep this quick
MAX_ONEHOT = 20            # rarer categories are grouped, as the baseline only needs a rough signal
MODEL_NAME = "HistGradientBoostingClassifier"


def _model(numeric: list[str], categorical: list[str]) -> Pipeline:
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), numeric),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore", max_categories=MAX_ONEHOT,
                                            sparse_output=False)), categorical),
    ])
    return make_pipeline(prep, HistGradientBoostingClassifier(random_state=RANDOM_STATE))


def baseline_auc(split: SplitResult, types: dict[str, str], target: str | None) -> float | None:
    """Mean cross-validated ROC AUC on train, or None when it doesn't apply
    (no target, regression, no usable feature, or a class too small to fold)."""
    if target is None or split.task != "classification":
        return None
    train = split.train
    y = train[target].astype(str)
    counts = y.value_counts()
    folds = min(CV_FOLDS, int(counts.min()))
    if len(counts) < 2 or folds < 2:
        return None
    if len(train) > MAX_ROWS:
        train, _, y, _ = train_test_split(train, y, train_size=MAX_ROWS, stratify=y, random_state=RANDOM_STATE)

    features = [c for c in train.columns if c != target]
    numeric = [c for c in features if types.get(c) == "numeric"]
    categorical = [c for c in features if types.get(c) == "categorical"]   # datetime columns are left out
    if not numeric and not categorical:
        return None
    X = train[numeric + categorical].copy()
    X[numeric] = X[numeric].apply(pd.to_numeric, errors="coerce")
    X[categorical] = X[categorical].astype(str).where(X[categorical].notna(), np.nan)   # mixed types -> text

    scoring = "roc_auc" if len(counts) == 2 else "roc_auc_ovr"
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scores = cross_val_score(_model(numeric, categorical), X, y, cv=cv, scoring=scoring)
    return round(float(np.mean(scores)), 3)


def learnability_warnings(split: SplitResult, target: str | None, auc: float | None) -> list[str]:
    """Separate warnings: a baseline AUC below ``AUC_MIN``, and a minority class with
    fewer than ``MINORITY_TEST_MIN`` rows in test (only counted, nothing is computed on test)."""
    out = []
    if auc is not None and auc < AUC_MIN:
        out.append(t("warning.baseline_auc_low", auc=auc, threshold=AUC_MIN, target=target,
                     model=MODEL_NAME))
    if target is not None and split.task == "classification":
        classes = split.train[target].dropna().unique()
        counts = split.test[target].value_counts().reindex(classes, fill_value=0)
        if not counts.empty and counts.min() < MINORITY_TEST_MIN:
            n = int(counts.min())
            out.append(t("warning.test_minority_small", cls=counts.idxmin(), count=n,
                         threshold=MINORITY_TEST_MIN, step=round(100 / n, 1) if n else 100))
    return out
