"""Hand-verified unit tests for src.evaluation.metrics (STEP-025)."""

from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.metrics import compute_binary_metrics


def test_compute_binary_metrics_matches_hand_calculated_counts() -> None:
    # Hand case: threshold = 0.50
    # True positives: 3 (scores 0.9, 0.8, 0.6)
    # False negatives: 2 (scores 0.4, 0.2)
    # False positives: 1 (score 0.7)
    # True negatives: 4 (scores 0.3, 0.2, 0.1, 0.05)
    y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0])
    y_score = np.array([0.9, 0.8, 0.6, 0.4, 0.2, 0.7, 0.3, 0.2, 0.1, 0.05])

    m = compute_binary_metrics(y_true, y_score, threshold=0.50)

    assert m["n_samples"] == 10
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (3, 1, 2, 4)
    assert m["accuracy"] == pytest.approx(0.70, abs=1e-9)
    assert m["pos_precision"] == pytest.approx(0.75, abs=1e-9)
    assert m["pos_recall_sensitivity"] == pytest.approx(0.60, abs=1e-9)
    assert m["specificity"] == pytest.approx(0.80, abs=1e-9)
    expected_pos_f1 = 2 * 0.75 * 0.60 / (0.75 + 0.60)
    expected_neg_f1 = 2 * (4 / 6) * 0.80 / ((4 / 6) + 0.80)
    assert m["pos_f1"] == pytest.approx(expected_pos_f1, abs=1e-9)
    assert m["macro_f1"] == pytest.approx((expected_pos_f1 + expected_neg_f1) / 2.0, abs=1e-9)
    assert 0.0 <= m["roc_auc"] <= 1.0
    assert 0.0 <= m["pr_auc"] <= 1.0


def test_compute_binary_metrics_handles_zero_denominator_and_bad_inputs() -> None:
    y_true = np.array([1, 1, 0, 0])
    # All predictions negative -> TP=0, FP=0 => pos_precision undefined (NaN)
    m = compute_binary_metrics(y_true, np.array([0.1, 0.2, 0.3, 0.4]), threshold=0.50)
    assert np.isnan(m["pos_precision"])
    assert m["pos_recall_sensitivity"] == 0.0
    assert m["specificity"] == 1.0

    with pytest.raises(ValueError, match="non-finite"):
        compute_binary_metrics(y_true, np.array([0.1, np.nan, 0.3, 0.4]))

    with pytest.raises(ValueError, match="Shape mismatch"):
        compute_binary_metrics(y_true, np.array([0.1, 0.2]))
