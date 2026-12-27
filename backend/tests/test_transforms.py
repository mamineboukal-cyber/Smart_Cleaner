import numpy as np
import pandas as pd
from sklearn.preprocessing import PowerTransformer

from app.profiling import iqr_fences
from app.transforms import ColumnPipeline

TRAIN = pd.DataFrame({"x": [1, 2, 3, np.nan]})
TEST = pd.DataFrame({"x": [100, 200, np.nan]})


def test_median_from_train_only():
    p = ColumnPipeline("x", "numeric", {"missing": "median"}).fit(TRAIN)
    assert p.transform(TEST, is_train=False)["x"].iloc[2] == 2.0


def test_mean_and_constant_fill():
    assert ColumnPipeline("x", "numeric", {"missing": "mean"}).fit(TRAIN).transform(TEST, False)["x"].iloc[2] == 2.0
    assert ColumnPipeline("x", "numeric", {"missing": "constant"}).fit(TRAIN).transform(TEST, False)["x"].iloc[2] == 0.0


def test_categorical_mode_and_missing_label():
    train = pd.DataFrame({"c": ["a", "a", "b", None]})
    test = pd.DataFrame({"c": [None, "b"]})
    mode = ColumnPipeline("c", "categorical", {"missing": "mode"}).fit(train).transform(test, False)
    assert list(mode["c"]) == ["a", "b"]
    miss = ColumnPipeline("c", "categorical", {"missing": "constant_missing"}).fit(train).transform(test, False)
    assert list(miss["c"]) == ["Missing", "b"]


def test_drop_rows_train_only():
    p = ColumnPipeline("x", "numeric", {"missing": "drop_rows"}).fit(TRAIN)
    assert list(p.train_rows_to_drop(TRAIN)) == [3]
    assert p.transform(TEST, is_train=False)["x"].isna().sum() == 0   # test imputed with train median
    assert p.transform(TEST, is_train=False)["x"].iloc[2] == 2.0


def test_cap_uses_train_fences():
    train = pd.DataFrame({"x": np.linspace(0, 10, 100)})
    _, _, lo, hi = iqr_fences(train["x"])
    p = ColumnPipeline("x", "numeric", {"outliers": "cap"}).fit(train)
    out = p.transform(pd.DataFrame({"x": [1e6, -1e6, 5.0]}), False)["x"]
    assert list(out) == [hi, lo, 5.0]


def test_outlier_drop_rows_train_only_and_test_capped():
    train = pd.DataFrame({"x": list(np.linspace(0, 10, 99)) + [1000.0]})
    p = ColumnPipeline("x", "numeric", {"outliers": "drop_rows"}).fit(train)
    assert list(p.train_rows_to_drop(train)) == [99]
    _, _, _, hi = iqr_fences(train["x"])
    assert p.transform(pd.DataFrame({"x": [1e6]}), False)["x"].iloc[0] == hi


def test_log1p_on_test_negative_is_finite():
    train = pd.DataFrame({"x": [0, 1, 2, 3, 100.0]})
    test = pd.DataFrame({"x": [-5.0, 1.0]})
    out = ColumnPipeline("x", "numeric", {"skewness": "log1p"}).fit(train).transform(test, False)
    assert np.isfinite(out["x"]).all() and out["x"].iloc[1] == np.log1p(1.0)


def test_sqrt_clips_to_train_min():
    train = pd.DataFrame({"x": [4.0, 9.0, 16.0]})
    out = ColumnPipeline("x", "numeric", {"skewness": "sqrt"}).fit(train).transform(pd.DataFrame({"x": [-1.0, 9.0]}), False)
    assert list(out["x"]) == [2.0, 3.0]


def test_yeo_johnson_fitted_on_train():
    rng = np.random.default_rng(0)
    train = pd.DataFrame({"x": list(rng.exponential(size=50) - 1) + [np.nan]})
    test = pd.DataFrame({"x": [100.0, np.nan]})
    p = ColumnPipeline("x", "numeric", {"skewness": "yeo_johnson"}).fit(train)
    ref = PowerTransformer(method="yeo-johnson", standardize=False).fit(train["x"].dropna().to_numpy().reshape(-1, 1))
    assert np.isclose(p.params["skewness"]["lambda"], ref.lambdas_[0])
    out = p.transform(test, False)["x"]
    assert np.isclose(out.iloc[0], ref.transform([[100.0]])[0, 0]) and np.isnan(out.iloc[1])


def test_drop_column_returns_empty():
    p = ColumnPipeline("x", "numeric", {"missing": "median", "id_like": "drop_column"}).fit(TRAIN)
    assert p.dropped and p.transform(TEST, False).shape == (3, 0)
    assert p.applied() == {"id_like": "drop_column"}


def test_datetime_extract():
    train = pd.DataFrame({"d": ["2020-01-15", "2021-06-30", None]})
    test = pd.DataFrame({"d": ["2022-03-01", None]}, index=[10, 11])
    out = ColumnPipeline("d", "datetime", {"datetime": "extract"}).fit(train).transform(test, False)
    assert list(out.columns) == ["d_year", "d_month", "d_day", "d_dayofweek"]
    assert list(out.index) == [10, 11]
    assert out.loc[10].tolist() == [2022, 3, 1, 1]   # 2022-03-01 is a Tuesday
    assert out.loc[11, "d_year"] == 2020             # NaT -> train median of the part (int)
    assert all(pd.api.types.is_integer_dtype(out[c]) for c in out)


def test_applied_reports_choices():
    p = ColumnPipeline("x", "numeric", {"missing": "median", "outliers": "none", "skewness": "log1p"}).fit(TRAIN)
    assert p.applied() == {"missing": "median", "skewness": "log1p"}


def test_index_preserved():
    test = pd.DataFrame({"x": [5.0, np.nan]}, index=["r1", "r2"])
    out = ColumnPipeline("x", "numeric", {"missing": "median"}).fit(TRAIN).transform(test, False)
    assert list(out.index) == ["r1", "r2"]


# ---------- steps 6-7: encoding and scaling ----------

def test_onehot_unseen_category_all_zero():
    p = ColumnPipeline("c", "categorical", {"encoding": "onehot"}).fit(pd.DataFrame({"c": ["a", "b"]}))
    out = p.transform(pd.DataFrame({"c": ["z", np.nan]}), False)
    assert (out.to_numpy() == 0).all() and list(out.columns) == ["c_a", "c_b"]


def test_onehot_known_category():
    p = ColumnPipeline("c", "categorical", {"encoding": "onehot"}).fit(pd.DataFrame({"c": ["b", "a"]}))
    out = p.transform(pd.DataFrame({"c": ["b"]}), False)
    assert out.iloc[0].tolist() == [0, 1]


def test_frequency_and_ordinal_unseen():
    train = pd.DataFrame({"c": ["a", "a", "a", "b"]})
    test = pd.DataFrame({"c": ["a", "b", "z", np.nan]})
    freq = ColumnPipeline("c", "categorical", {"encoding": "frequency"}).fit(train).transform(test, False)
    assert freq["c"].tolist() == [0.75, 0.25, 0.0, 0.0]
    ordi = ColumnPipeline("c", "categorical", {"encoding": "ordinal"}).fit(train).transform(test, False)
    assert ordi["c"].tolist() == [0, 1, -1, -1]


def test_missing_then_encoding_uses_imputed_category():
    train = pd.DataFrame({"c": ["a", None]})
    p = ColumnPipeline("c", "categorical", {"missing": "constant_missing", "encoding": "onehot"}).fit(train)
    assert list(p.transform(train, True).columns) == ["c_Missing", "c_a"]


def test_standard_scaler_uses_train_mean_std():
    train = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]})
    p = ColumnPipeline("x", "numeric", {"scaling": "standard"}).fit(train)
    v = p.transform(pd.DataFrame({"x": [10.0, np.nan]}), False)["x"]
    assert np.isclose(v.iloc[0], (10 - 2.5) / train["x"].std(ddof=0)) and np.isnan(v.iloc[1])


def test_minmax_and_robust_use_train_values():
    train = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0, 4.0]})
    mm = ColumnPipeline("x", "numeric", {"scaling": "minmax"}).fit(train).transform(pd.DataFrame({"x": [8.0]}), False)
    assert mm["x"].iloc[0] == 2.0
    rb = ColumnPipeline("x", "numeric", {"scaling": "robust"}).fit(train).transform(pd.DataFrame({"x": [4.0]}), False)
    assert rb["x"].iloc[0] == 1.0   # (4 - median 2) / IQR 2


def test_robust_scaler_zero_iqr_safe():
    train = pd.DataFrame({"x": [5.0] * 10})
    for opt in ("standard", "minmax", "robust"):
        out = ColumnPipeline("x", "numeric", {"scaling": opt}).fit(train).transform(pd.DataFrame({"x": [7.0]}), False)
        assert np.isfinite(out["x"]).all()


def test_scaling_fitted_after_imputation():
    train = pd.DataFrame({"x": [0.0, 10.0, np.nan]})
    p = ColumnPipeline("x", "numeric", {"missing": "constant", "scaling": "standard"}).fit(train)
    filled = pd.Series([0.0, 10.0, 0.0])
    assert np.isclose(p.params["scaling"]["center"], filled.mean())


def test_time_only_extracts_hour_and_minute():
    import datetime as dt

    train = pd.DataFrame({"heure": ["14:32:05", "09:15:00", "10:00:00", None]})
    test = pd.DataFrame({"heure": [dt.time(23, 7), None]}, index=[10, 11])   # Excel time cells
    p = ColumnPipeline("heure", "datetime", {"datetime": "extract"}).fit(train)
    out = p.transform(test, False)
    assert list(out.columns) == ["heure_hour", "heure_minute"]
    assert out.loc[10].tolist() == [23, 7]
    assert out.loc[11].tolist() == [10, 15]   # NaT -> train median of each part
    assert p.params["datetime"]["parts"] == ["hour", "minute"]


def test_datetime_order_fitted_on_train_reused_on_test():
    """Train shows dd/mm (27/09); test alone would look mm/dd (02/13). Test must follow train."""
    train = pd.DataFrame({"d": ["27/09/2025", "15/03/2025", "05/01/2025"]})
    test = pd.DataFrame({"d": ["05/01/2025", "02/13/2025"]})
    p = ColumnPipeline("d", "datetime", {"datetime": "extract"}).fit(train)
    assert p.params["datetime"]["dayfirst"] is True
    out = p.transform(test, False)
    assert out.loc[0, ["d_month", "d_day"]].tolist() == [1, 5]          # 5 January, not 1 May


def test_indicator_marks_imputed_rows_in_train_and_test():
    """Mean-filled then scaled, a missing row is exactly 0 like any average row; the indicator tells them apart."""
    choices = {"missing": "mean", "missing_indicator": "add_indicator", "scaling": "standard"}
    p = ColumnPipeline("x", "numeric", choices).fit(TRAIN)
    tr, te = p.transform(TRAIN, True), p.transform(TEST, False)
    assert list(tr.columns) == ["x", "x_was_missing"]
    assert tr["x_was_missing"].tolist() == [0, 0, 0, 1] and te["x_was_missing"].tolist() == [0, 0, 1]
    assert tr["x"].iloc[3] == 0.0 and tr["x"].iloc[1] == 0.0   # the ambiguity the indicator resolves
    assert p.applied() == {"missing": "mean", "missing_indicator": "add_indicator", "scaling": "standard"}


def test_no_indicator_unless_chosen():
    p = ColumnPipeline("x", "numeric", {"missing": "mean", "missing_indicator": "none"}).fit(TRAIN)
    assert list(p.transform(TEST, False).columns) == ["x"]


def test_indicator_for_extracted_dates_counts_unparseable_as_missing():
    train = pd.DataFrame({"d": ["2025-01-05", None, "not a date", "2025-03-01"]})
    p = ColumnPipeline("d", "datetime", {"datetime": "extract", "missing_indicator": "add_indicator"}).fit(train)
    assert p.transform(train, True)["d_was_missing"].tolist() == [0, 1, 1, 0]


def test_indicator_for_categorical():
    train = pd.DataFrame({"c": ["a", None, "b"]})
    p = ColumnPipeline("c", "categorical", {"missing": "mode", "missing_indicator": "add_indicator"}).fit(train)
    assert p.transform(train, True)["c_was_missing"].tolist() == [0, 1, 0]


def test_ordinal_keeps_numeric_order():
    """Sorting categories as text put 10 between 1 and 2."""
    train = pd.DataFrame({"s": [1, 2, 10, 3, 9]})
    out = ColumnPipeline("s", "categorical", {"encoding": "ordinal"}).fit(train).transform(train, True)
    assert out["s"].tolist() == [0, 1, 4, 2, 3]


def test_ordinal_text_categories_still_sorted_as_text():
    train = pd.DataFrame({"c": ["b", "a", "c"]})
    out = ColumnPipeline("c", "categorical", {"encoding": "ordinal"}).fit(train).transform(train, True)
    assert out["c"].tolist() == [1, 0, 2]


def test_as_numeric_keeps_values_including_unseen_test_values():
    train = pd.DataFrame({"s": [1, 2, 3, None]})
    test = pd.DataFrame({"s": [11, 2, None]})
    p = ColumnPipeline("s", "categorical", {"missing": "mode", "encoding": "as_numeric"}).fit(train)
    assert p.transform(train, True)["s"].tolist() == [1.0, 2.0, 3.0, 1.0]
    assert p.transform(test, False)["s"].tolist() == [11.0, 2.0, 1.0]
    assert p.applied() == {"missing": "mode", "encoding": "as_numeric"}
