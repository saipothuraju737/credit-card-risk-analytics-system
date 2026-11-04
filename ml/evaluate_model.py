"""Metric helpers shared by training and (optionally) re-evaluation of the saved model."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve, classification_report)


def _downsample(*arrays, n=80):
    m = len(arrays[0])
    if m <= n:
        return [a.tolist() for a in arrays]
    idx = np.unique(np.linspace(0, m - 1, n).astype(int))
    return [np.asarray(a)[idx].tolist() for a in arrays]


def binary_metrics(y_true, y_pred, scores, proba: bool) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    rep = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores),
        "average_precision": average_precision_score(y_true, scores),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "class_report": {k: {m: float(v) for m, v in rep[k].items()} for k in ("0", "1")},
    }
    if proba:
        out["brier_score"] = brier_score_loss(y_true, scores)
    fpr, tpr, _ = roc_curve(y_true, scores)
    out["roc_curve"] = dict(zip(("fpr", "tpr"), _downsample(fpr, tpr)))
    p, r, _ = precision_recall_curve(y_true, scores)
    out["pr_curve"] = dict(zip(("precision", "recall"), _downsample(p, r)))
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in out.items()}


def threshold_table(y_true, proba, cost_fn: float, cost_fp: float, grid=None) -> list[dict]:
    y_true = np.asarray(y_true)
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2) if grid is None else grid
    rows = []
    for t in grid:
        pred = proba >= t
        tp = int(((pred == 1) & (y_true == 1)).sum()); fp = int(((pred == 1) & (y_true == 0)).sum())
        fn = int(((pred == 0) & (y_true == 1)).sum()); tn = int(((pred == 0) & (y_true == 0)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        rows.append({"threshold": float(t), "precision": prec, "recall": rec, "f1": f1, "fp": fp, "fn": fn,
                     "cost_per_customer": (cost_fn * fn + cost_fp * fp) / len(y_true),
                     "flagged_share": float(pred.mean())})
    return rows
