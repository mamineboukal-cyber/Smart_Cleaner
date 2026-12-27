"""Diagnostics from out-of-fold predictions, never the held-out test set."""
import numpy as np
from sklearn import metrics as m


def summarize(truth, prediction, probability, classes, positive):
    if not classes:
        return dict(metrics={"MAE": float(m.mean_absolute_error(truth, prediction)),
                             "R²": float(m.r2_score(truth, prediction))})
    binary = len(classes) == 2
    opts = dict(average="binary", pos_label=positive) if binary else dict(average="macro")
    p, r, f, _ = m.precision_recall_fscore_support(truth, prediction, zero_division=0, **opts)
    curves, areas, pr = [], [], []
    for i, label in enumerate(classes):
        if binary and label != positive:
            continue
        actual = truth == label
        scores = probability[:, i]
        fpr, tpr, _ = m.roc_curve(actual, scores)
        precision, recall, _ = m.precision_recall_curve(actual, scores)
        areas.append(float(m.auc(fpr, tpr)))
        pr.append(float(m.auc(recall, precision)))
        # Limit the plot size only after computing the full area.
        idx = np.linspace(0, len(fpr)-1, min(len(fpr), 160), dtype=int)
        curves.append(dict(label=label, area=areas[-1],
                           points=np.column_stack([fpr[idx], tpr[idx]]).round(5).tolist()))
    return dict(classes=classes, curves=curves,
                matrix=m.confusion_matrix(truth, prediction, labels=classes).tolist(),
                metrics={"Precision": float(p), "Recall": float(r), "F1": float(f),
                         "ROC AUC": float(np.mean(areas)), "PR AUC": float(np.mean(pr))})
