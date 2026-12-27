"""Resample already selected predictors from one training partition."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, SMOTENC
from sklearn.preprocessing import StandardScaler


def resample(method, result, x, y):
    if method == "none":
        return x, y

    groups, numeric = {}, []
    for col in x:
        source = result.sources[col]
        pipe = result.pipelines[source]
        if pipe.adds_indicator and col == f"{source}_was_missing":
            groups[("indicator", source)] = [col]
        elif "encoding" in pipe.params or pipe.extracts_dates or (
            not pipe.numeric and pipe.applied().get("encoding") != "as_numeric"
        ):
            groups.setdefault(("category", source), []).append(col)
        else:
            numeric.append(col)

    if not numeric:
        raise ValueError("SMOTE and SMOTENC need a numeric predictor. Keep one or disable balancing.")
    if groups and method == "smote":
        raise ValueError("Selected features include categories. Choose SMOTENC.")
    if not groups and method == "smotenc":
        raise ValueError("Only numeric features remain. Choose SMOTE.")

    counts = y.value_counts()
    if counts.min() == counts.max():
        return x, y
    if counts.min() < 2:
        raise ValueError("Balancing needs at least two training rows per class in every fold.")
    if int(counts.max()) * len(counts) * len(x.columns) > 20_000_000:
        raise ValueError("Balanced data would exceed 20 million cells. Reduce features or disable balancing.")

    # Standardize for neighbor distances only. Restore the model's original units below.
    scaler = StandardScaler()
    parts = [scaler.fit_transform(x[numeric])]
    patterns = []
    for cols in groups.values():
        # Treat all selected one-hot bits from one input as a single category.
        values, codes = np.unique(x[cols].to_numpy(), axis=0, return_inverse=True)
        patterns.append((cols, values))
        parts.append(codes.reshape(-1, 1))
    params = dict(random_state=42, k_neighbors=min(5, int(counts.min()) - 1))
    if groups:
        sampler = SMOTENC(categorical_features=list(range(len(numeric), len(numeric) + len(groups))), **params)
    else:
        sampler = SMOTE(**params)
    data, labels = sampler.fit_resample(np.hstack(parts), y.to_numpy())
    extra = data[len(x):]
    rows = pd.DataFrame(scaler.inverse_transform(extra[:, :len(numeric)]), columns=numeric)
    for i, (cols, values) in enumerate(patterns, start=len(numeric)):
        rows[cols] = values[extra[:, i].astype(int)]
    return pd.concat([x, rows[x.columns]], ignore_index=True), pd.Series(labels, name=y.name)
