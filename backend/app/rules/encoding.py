"""Spec §8 rules 8 (encoding, categorical) and 9 (scaling, numeric).

``check_scaling`` is also re-run on a column *after* its earlier steps
(imputation, capping, log...), with stats recomputed on the transformed
values, because those steps change the outlier share it decides on.
"""

import pandas as pd

from app.findings import (
    AS_NUMERIC, DROP_COLUMN, ENCODING, FREQUENCY, MINMAX, NONE, ONEHOT, ORDINAL, ROBUST, SCALING, STANDARD,
    Finding,
)
from app.i18n import t
from app.rules.context import alternatives

ONEHOT_MAX_CATEGORIES = 10   # beyond 10, one-hot adds too many sparse columns
ROBUST_MIN_OUTLIER_PCT = 5   # > 5% outliers -> RobustScaler
ORDERED_MIN_LEVELS = 3       # a gap-free integer range of >= 3 levels is an ordered scale (2 levels: no order to lose)


def integer_range(s: pd.Series) -> tuple[int, int] | None:
    """(min, max) when the non-null values are integers covering every value from min
    to max (a 1-10 score, a 1-3 class), with at least ``ORDERED_MIN_LEVELS`` levels; else None."""
    if pd.api.types.is_bool_dtype(s):
        return None
    values = pd.to_numeric(s.dropna(), errors="coerce")
    if values.empty or values.isna().any() or not (values == values.round()).all():
        return None
    levels = values.nunique()
    lo, hi = int(values.min()), int(values.max())
    if levels < ORDERED_MIN_LEVELS or hi - lo + 1 != levels:
        return None
    return lo, hi


def check_encoding(s: pd.Series, ctx) -> Finding | None:
    if ctx.col_type != "categorical":
        return None
    n = ctx.stats["n_unique"]
    bounds = integer_range(s)
    if bounds is not None:
        # One-hot would split an ordered scale into unrelated columns and lose the order.
        lo, hi = bounds
        reason = t("reason.encoding.as_numeric", n_unique=n, min=lo, max=hi, max_minus_one=hi - 1)
        return Finding(str(s.name), ENCODING, {"n_unique": n, "min": lo, "max": hi}, AS_NUMERIC, reason,
                       alternatives(AS_NUMERIC, ORDINAL, ONEHOT, FREQUENCY, DROP_COLUMN))
    rec = ONEHOT if n <= ONEHOT_MAX_CATEGORIES else FREQUENCY
    reason = t(f"reason.encoding.{rec}", n_unique=n, threshold=ONEHOT_MAX_CATEGORIES)
    return Finding(str(s.name), ENCODING, {"n_unique": n}, rec, reason,
                   alternatives(ONEHOT, ORDINAL, FREQUENCY, DROP_COLUMN))


def check_scaling(s: pd.Series, ctx) -> Finding | None:
    if ctx.col_type != "numeric":
        return None
    pct = ctx.stats.get("outlier_pct") or 0
    rec = ROBUST if pct > ROBUST_MIN_OUTLIER_PCT else STANDARD
    reason = t(f"reason.scaling.{rec}", outlier_pct=pct, threshold=ROBUST_MIN_OUTLIER_PCT)
    return Finding(str(s.name), SCALING, {"outlier_pct": pct}, rec, reason,
                   alternatives(STANDARD, MINMAX, ROBUST, NONE))
