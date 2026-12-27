"""Compare source-column counts with fold-local rankings and a final training ranking."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, confusion_matrix, mean_squared_error
from sklearn.model_selection import KFold
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

SEED = 42


def rank(frame, y, fit, orders, categorical):
    blocks, scores = {}, {}
    response = y[fit].reshape(len(fit), -1)
    centered = response - response.mean(axis=0)
    for name, col in frame.items():
        if name in orders:
            col = col.astype(str).map({v: i for i, v in enumerate(orders[name])})
        elif name == "heure" and col.iloc[fit].dropna().astype(str).str.match(r"^\d\d:\d\d").all():
            col = col.astype("string").str[:2]
        elif name == "date" or pd.api.types.is_datetime64_any_dtype(col):
            parsed = pd.to_datetime(col, format="mixed", dayfirst=True, errors="coerce")
            if parsed.iloc[fit].notna().any():
                col = parsed.dt.day_name()
        if name in orders or (pd.api.types.is_numeric_dtype(col) and name not in categorical):
            values = col.to_numpy(dtype=float, na_value=np.nan)
            known = values[fit][np.isfinite(values[fit])]
            block = np.where(np.isfinite(values), values, np.median(known) if known.size else 0)[:, None]
        else:
            labels = col.astype("string").str.normalize("NFC").str.strip().fillna("Unknown")
            if labels.iloc[fit].nunique() > 200:
                raise ValueError(f"Drop high-cardinality column {name} before running Pearson.")
            values = labels.to_numpy(dtype=str).reshape(-1, 1)
            block = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(values[fit]).transform(values)
        blocks[name] = block
        x = block[fit] - block[fit].mean(axis=0)
        denom = np.outer(np.linalg.norm(x, axis=0), np.linalg.norm(centered, axis=0))
        scores[name] = float(np.max(np.abs(x.T @ centered) / np.where(denom, denom, 1)))
    return sorted(scores, key=scores.get, reverse=True), scores, blocks


def cleaned_rank(result, target, task):
    """Group encoded outputs by source. Only fitted training rows determine scores."""
    from app.features import matrix
    train = matrix(result.train.drop(columns=target))
    combined = pd.concat([train, result.test[train.columns]], ignore_index=True)
    values = matrix(combined)
    y = result.train[target]
    response = (pd.get_dummies(y.astype(str)).to_numpy(dtype=float) if task == "classification"
                else y.to_numpy(dtype=float)[:, None])
    centered = response - response.mean(axis=0)
    x = train.to_numpy() - train.to_numpy().mean(axis=0)
    denom = np.outer(np.linalg.norm(x, axis=0), np.linalg.norm(centered, axis=0))
    corr = np.max(np.abs(x.T @ centered) / np.where(denom, denom, 1), axis=1)
    scores, groups = {}, {}
    for col, score in zip(train, corr):
        source = result.sources[col]
        groups.setdefault(source, []).append(col)
        scores[source] = max(scores.get(source, 0.0), float(score))
    return sorted(scores, key=scores.get, reverse=True), scores, {
        name: values[cols].to_numpy() for name, cols in groups.items()}


def model_inputs(blocks, names, fit, val, model):
    x = np.hstack([blocks[c] for c in names])
    a, b = x[fit], x[val]
    if model == "KNN":
        scaler = StandardScaler().fit(a)
        a, b = scaler.transform(a), scaler.transform(b) if len(b) else b
    return a, b


def export_inputs(split, target, recipe):
    """Refit the same transformations on the training partition only."""
    from app.transforms import ApplyResult
    names = recipe["features"]
    frame = pd.concat([split.train[names], split.test[names]], ignore_index=True)
    fit = np.arange(len(split.train))
    val = np.arange(len(fit), len(frame))
    _, _, blocks = rank(frame, np.zeros(len(frame)), fit, recipe["orders"], recipe["categorical"])
    a, b = model_inputs(blocks, names, fit, val, recipe["model"])
    sources = {}
    for name in names:
        width = blocks[name].shape[1]
        for j in range(width):
            key = name if width == 1 else f"{name}__{j}"
            while key in sources or key == target:
                key += "_"
            sources[key] = name

    def attach(values, part):
        out = pd.DataFrame(values, columns=list(sources), index=part.index)
        out[target] = part[target]
        return out

    return ApplyResult(attach(a, split.train), attach(b, split.test),
                       {c: {"selection": "drop_column"} for c in split.train if c not in names and c != target},
                       sources=sources)


def run(train, target, positive=None, folds=5, orders=None, categorical=(), task="classification", prepare=None):
    frame = train.drop(columns=[target] if prepare else [target, "transaction_id", "client_id"], errors="ignore")
    if frame.shape[1] < 3:
        raise ValueError("Keep at least three predictors.")
    regression = task == "regression"
    classes = [] if regression else sorted(train[target].astype(str).unique().tolist())
    binary = len(classes) == 2
    if regression:
        y = train[target].to_numpy(dtype=float)
        if not np.isfinite(y).all() or len(y) < 3:
            raise ValueError("Regression needs at least three finite target values.")
        count = min(folds, len(y))
        cv = KFold(count, shuffle=True, random_state=SEED)
        models = {"Random Forest": RandomForestRegressor(random_state=SEED),
                  "KNN": KNeighborsRegressor(weights="distance"),
                  "Decision Tree": DecisionTreeRegressor(random_state=SEED)}
        metric = "RMSE"
    else:
        if binary:
            if positive not in classes:
                raise ValueError("Choose a positive class.")
            classes.remove(positive)
            classes.append(positive)
        if len(classes) < 2 or len(classes) > 50:
            raise ValueError("Choose a classification target with 2 to 50 classes.")
        y = pd.Categorical(train[target].astype(str), categories=classes).codes.astype(int)
        count = min(folds, int(np.bincount(y).min()))
        if count < 2:
            raise ValueError("Each class needs at least two training rows.")
        cv = StratifiedKFold(count, shuffle=True, random_state=SEED)
        models = {"Random Forest": RandomForestClassifier(class_weight="balanced", random_state=SEED),
                  "KNN": KNeighborsClassifier(weights="distance"),
                  "Decision Tree": DecisionTreeClassifier(class_weight="balanced", random_state=SEED)}
        metric = "F2" if binary else "Macro F2"
    response = y if regression or binary else np.eye(len(classes))[y]
    if prepare:
        final_names, final_scores = cleaned_rank(prepare(train, train.iloc[:0]), target, task)[:2]
        frame = frame[final_names]
        if len(final_names) < 3:
            raise ValueError("Keep at least three predictors after cleaning.")
    rows = [dict(k=k, scores={m: [] for m in models},
                 matrices={} if regression else {m: np.zeros((len(classes), len(classes)), dtype=int) for m in models})
            for k in range(frame.shape[1], 2, -1)]
    rankings = []
    with threadpool_limits(limits=1):
        for fit, val in cv.split(frame, y):
            train_y, val_y = y[fit], y[val]
            if prepare:
                result = prepare(train.iloc[fit], train.iloc[val])
                names, _, blocks = cleaned_rank(result, target, task)
                train_y = y[train.index.get_indexer(result.train.index)]
                if not regression and len(np.unique(train_y)) != len(classes):
                    raise ValueError("A class disappeared after cleaning. Change row removal settings.")
                fit = np.arange(len(train_y))
                val = np.arange(len(train_y), len(train_y) + len(val_y))
            else:
                names, _, blocks = rank(frame, response, fit, orders or {}, categorical)
            rankings.append(names)
            for row in rows:
                for name, model in models.items():
                    a, b = model_inputs(blocks, names[:row["k"]], fit, val, name)
                    if name == "KNN":
                        model.set_params(n_neighbors=min(5, len(fit)))
                    pred = model.fit(a, train_y).predict(b)
                    if regression:
                        value = np.sqrt(mean_squared_error(val_y, pred))
                    else:
                        value = fbeta_score(val_y, pred, beta=2, average="binary" if binary else "macro", zero_division=0)
                        row["matrices"][name] += confusion_matrix(val_y, pred, labels=np.arange(len(classes)))
                    row["scores"][name].append(float(value))

    if prepare:
        names, corr = final_names, final_scores
    else:
        names, corr, _ = rank(frame, response, np.arange(len(y)), orders or {}, categorical)
    split_name = "shuffled" if regression else "stratified"
    label = f" | positive {positive}" if binary else ""
    lines = [f"Target {target}{label} | {len(y)} training rows | {count} {split_name} folds | seed {SEED}",
             f"Mean validation {metric} by subset size. Listed subsets use the full training ranking.",
             "Absolute Pearson r (max across one-hot indicators, constants score zero):"]
    lines.extend(f"{c}: {corr[c]:.8f}" for c in names)
    lines.append("Fold rankings (take the first k in each fold):")
    lines.extend(f"{i}: {ranking}" for i, ranking in enumerate(rankings, 1))
    direction = -1 if regression else 1
    for i, row in enumerate(rows):
        row["matrices"] = {m: matrix.tolist() for m, matrix in row["matrices"].items()}
        k = row["k"]
        row["features"] = names[:k]
        row["mean"] = {m: float(np.mean(v)) for m, v in row["scores"].items()}
        lines.append(f"\nIteration {i}" + ("" if i else " - Baseline"))
        if i:
            lines.extend([f"Feature removed: {names[k]}", f"Cumulative removed features: {names[k:][::-1]}"])
        else:
            lines.append("Removed features: None")
        lines.extend([f"Remaining features: {names[:k]}", f"Number of remaining features: {k}", ""])
        for m, value in row["mean"].items():
            scores = ", ".join(f"{v:.6f}" for v in row["scores"][m])
            lines.append(f"{m} {metric}{'' if regression else '-score'}: {value:.6f} (folds: {scores})")
        lines.append("-" * 40)
    lines.extend(["\nFinal Summary", "Best iteration for each algorithm:"])
    best = {}
    for m in models:
        i = max(range(len(rows)), key=lambda j: (direction * rows[j]["mean"][m], j))
        value = rows[i]["mean"][m]
        best[m] = dict(iteration=i, score=value, features=rows[i]["features"], gain=direction * (value-rows[0]["mean"][m]))
        lines.append(f"- {m}: iteration {i}, {metric} {value:.6f}, change {best[m]['gain']:+.6f}, {rows[i]['features']}")
    winner = max(best, key=lambda m: (direction * best[m]["score"], best[m]["iteration"]))
    top = best[winner]
    lines.extend(["", f"Best overall algorithm: {winner}", f"Optimal feature subset: {top['features']}",
                  f"{'Lowest RMSE' if regression else 'Highest ' + metric + '-score'}: {top['score']:.6f}", f"Performance improvement over baseline: {top['gain']:+.6f}"])
    k = len(top["features"])
    stability = {c: sum(c in fold[:k] for fold in rankings) for c in names}
    lines.append(f"Fold selection counts at k={k}: {stability}")
    return dict(classes=classes, metric=metric, stability=stability, rows=rows, best=best, winner=winner, folds=count, log="\n".join(lines)+"\n")
