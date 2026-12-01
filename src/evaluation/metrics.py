"""Unified evaluation metrics contract for binary Dengue screening (STEP-025)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else float("nan")


def compute_binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float = 0.50,
) -> dict[str, float | int]:
    """Compute full classification, ranking, and calibration metrics for positive class 1."""
    y_t = np.asarray(y_true, dtype=int)
    y_s = np.asarray(y_score, dtype=float)

    if y_t.shape != y_s.shape:
        raise ValueError(f"Shape mismatch between y_true {y_t.shape} and y_score {y_s.shape}")
    if not np.isfinite(y_s).all():
        raise ValueError("y_score contains non-finite values (NaN or inf).")
    unique_labels = set(np.unique(y_t).tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(f"y_true must contain binary labels in {{0, 1}}; got {unique_labels}")

    y_pred = (y_s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_t, y_pred, labels=[0, 1]).ravel()

    accuracy = _safe_div(tp + tn, tp + tn + fp + fn)
    pos_precision = _safe_div(tp, tp + fp)
    pos_recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    neg_precision = _safe_div(tn, tn + fn)

    pos_f1 = _safe_div(2.0 * pos_precision * pos_recall, pos_precision + pos_recall)
    neg_f1 = _safe_div(2.0 * neg_precision * specificity, neg_precision + specificity)
    macro_f1 = (
        float((pos_f1 + neg_f1) / 2.0)
        if np.isfinite(pos_f1) and np.isfinite(neg_f1)
        else float("nan")
    )

    if len(unique_labels) == 2:
        roc_auc = float(roc_auc_score(y_t, y_s))
        pr_auc = float(average_precision_score(y_t, y_s))
    else:
        roc_auc = float("nan")
        pr_auc = float("nan")

    # Clip scores into [0, 1] only if probability-like; Brier requires probabilities
    brier = float(brier_score_loss(y_t, np.clip(y_s, 0.0, 1.0)))

    return {
        "n_samples": int(len(y_t)),
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "accuracy": accuracy,
        "pos_precision": pos_precision,
        "pos_recall_sensitivity": pos_recall,
        "specificity": specificity,
        "pos_f1": pos_f1,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier,
    }
