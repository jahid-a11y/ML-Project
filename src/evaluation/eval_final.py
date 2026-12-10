"""Single-shot held-out test confirmation evaluator (`STEP-044` / `EVAL001`, N=153)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, precision_recall_curve, roc_curve

from src.data.load_dengue import EXPECTED_RAW_SHA256, TARGET_COLUMN, get_project_root, load_raw_dengue
from src.data.make_split import load_split_indices
from src.evaluation.metrics import compute_binary_metrics
from src.models.catalog import instantiate_estimator, load_model_catalog
from src.models.export_frozen import FROZEN_DIR_REL, FROZEN_JOBLIB_NAME, MODEL_CARD_NAME
from src.models.run_baseline import _positive_scores
from src.preprocessing.cleaners import DengueCleaner
from src.preprocessing.pipelines import build_full_pipeline
from src.preprocessing.schema import PREDICTOR_COLUMNS, encode_target


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _bootstrap_cis(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Compute stratified-resampling percentile 95% CIs on the N=153 test split."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    keys = ["accuracy", "pos_precision", "pos_recall_sensitivity", "specificity", "pos_f1", "roc_auc", "pr_auc", "brier_score"]
    samples: dict[str, list[float]] = {k: [] for k in keys}
    for _ in range(n_boot):
        boot_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        boot_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([boot_pos, boot_neg])
        m = compute_binary_metrics(y_true[idx], y_score[idx], threshold=threshold)
        for k in keys:
            val = float(m[k])
            if np.isfinite(val):
                samples[k].append(val)

    return {
        k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
        for k, v in samples.items()
    }


def _subgroup_table(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float,
) -> pd.DataFrame:
    """Compute descriptive subgroup performance across demographic/geographic/cleaning strata."""
    cleaned = DengueCleaner().transform(X_test)

    strata: list[tuple[str, str, pd.Series]] = [
        ("Gender", "Male", cleaned["gender"] == 1.0),
        ("Gender", "Female", cleaned["gender"] == 0.0),
        ("Location", "Dhaka", cleaned["district"] == "Dhaka"),
        ("Location", "Non-Dhaka", cleaned["district"] != "Dhaka"),
        ("Area Type", "Urban", cleaned["area_type"] == "Urban"),
        ("Area Type", "Semi-urban / Rural", cleaned["area_type"] != "Urban"),
        ("Temp Integrity", "Clean Numeric Temp", cleaned["temp_missing_flag"] == 0.0),
        ("Temp Integrity", "Imputed / Missing Temp", cleaned["temp_missing_flag"] == 1.0),
    ]

    rows: list[dict[str, Any]] = []
    for group_var, group_val, mask in strata:
        m_arr = mask.to_numpy(dtype=bool)
        n = int(m_arr.sum())
        if n == 0:
            rows.append(
                {
                    "subgroup_variable": group_var,
                    "subgroup": group_val,
                    "n_test": 0,
                    "n_positive": 0,
                    "n_negative": 0,
                    "tp": 0,
                    "fp": 0,
                    "fn": 0,
                    "tn": 0,
                    "accuracy": np.nan,
                    "sensitivity": np.nan,
                    "specificity": np.nan,
                    "roc_auc": np.nan,
                    "sample_note": "Zero samples in SPLIT001 test",
                }
            )
            continue

        yt = y_test[m_arr]
        ys = y_score[m_arr]
        met = compute_binary_metrics(yt, ys, threshold=threshold)
        note = "Low-n warning (descriptive only)" if n < 30 else "Adequate descriptive stratum"
        rows.append(
            {
                "subgroup_variable": group_var,
                "subgroup": group_val,
                "n_test": n,
                "n_positive": int((yt == 1).sum()),
                "n_negative": int((yt == 0).sum()),
                "tp": int(met["tp"]),
                "fp": int(met["fp"]),
                "fn": int(met["fn"]),
                "tn": int(met["tn"]),
                "accuracy": round(float(met["accuracy"]), 4),
                "sensitivity": round(float(met["pos_recall_sensitivity"]), 4),
                "specificity": round(float(met["specificity"]), 4),
                "roc_auc": round(float(met["roc_auc"]), 4) if np.isfinite(met["roc_auc"]) else np.nan,
                "sample_note": note,
            }
        )
    return pd.DataFrame(rows)


def _generate_figures(
    *,
    y_test: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
    metrics: dict[str, Any],
    fig_dir: Path,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    y_pred = (y_score >= threshold).astype(int)

    # FIG14: Confusion Matrix + ROC Curve + Precision-Recall Curve on Held-Out Test (N=153)
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6))

    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Negative (0)", "Positive (1)"])
    disp.plot(ax=axes[0], cmap="Blues", colorbar=False, values_format="d")
    axes[0].set_title(f"Confusion Matrix @ Threshold {threshold:.2f}\n(N={metrics['n_samples']}, Acc={metrics['accuracy']:.4f})", fontweight="bold")

    fpr, tpr, _ = roc_curve(y_test, y_score)
    axes[1].plot(fpr, tpr, color="#dc2626", lw=2.3, label=f"TUNE-GB (ROC-AUC = {metrics['roc_auc']:.4f})")
    axes[1].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    axes[1].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[1].set_ylabel("True Positive Rate (Sensitivity)")
    axes[1].set_title("Held-Out Test ROC Curve", fontweight="bold")
    axes[1].legend(loc="lower right")
    axes[1].grid(alpha=0.25)

    prec, rec, _ = precision_recall_curve(y_test, y_score)
    prev = float(np.mean(y_test))
    axes[2].plot(rec, prec, color="#4f46e5", lw=2.3, label=f"TUNE-GB (PR-AUC = {metrics['pr_auc']:.4f})")
    axes[2].axhline(prev, color="gray", ls="--", lw=1.0, label=f"Majority baseline ({prev:.3f})")
    axes[2].set_xlabel("Recall (Sensitivity)")
    axes[2].set_ylabel("Precision (PPV)")
    axes[2].set_title("Held-Out Test Precision-Recall Curve", fontweight="bold")
    axes[2].legend(loc="lower left")
    axes[2].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(fig_dir / "FIG14_final_confusion_and_roc_pr.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # FIG15: Reliability / Calibration Curve + Probability Separation Histogram on Held-Out Test (N=153)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    prob_true, prob_pred = calibration_curve(y_test, y_score, n_bins=8, strategy="uniform")
    axes[0].plot(prob_pred, prob_true, "s-", color="#059669", lw=2.0, label=f"TUNE-GB (Brier = {metrics['brier_score']:.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.0, label="Perfect Calibration")
    axes[0].set_xlabel("Mean Predicted Screening Probability")
    axes[0].set_ylabel("Observed Dengue Positive Fraction")
    axes[0].set_title("Held-Out Test Reliability Diagram (N=153)", fontweight="bold")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.25)

    axes[1].hist(y_score[y_test == 0], bins=16, range=(0, 1), alpha=0.65, color="#0284c7", edgecolor="black", label=f"True Negative (n={(y_test == 0).sum()})")
    axes[1].hist(y_score[y_test == 1], bins=16, range=(0, 1), alpha=0.65, color="#dc2626", edgecolor="black", label=f"True Positive (n={(y_test == 1).sum()})")
    axes[1].axvline(threshold, color="black", ls="--", lw=1.8, label=f"Locked Threshold ({threshold:.2f})")
    axes[1].set_xlabel("Predicted P(Dengue Positive)")
    axes[1].set_ylabel("Test Case Count")
    axes[1].set_title("Score Separation & Decision Threshold", fontweight="bold")
    axes[1].legend(loc="upper center")
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(fig_dir / "FIG15_final_calibration.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_final_test_evaluation() -> dict[str, Any]:
    """Verify frozen pipeline SHA-256 and score untouched SPLIT001 test (N=153) once."""
    root = get_project_root()
    card_path = root / FROZEN_DIR_REL / MODEL_CARD_NAME
    joblib_path = root / FROZEN_DIR_REL / FROZEN_JOBLIB_NAME

    card = json.loads(card_path.read_text(encoding="utf-8"))
    actual_sha = _sha256_file(joblib_path)
    if actual_sha != card["artifact_sha256"]:
        raise ValueError(f"Frozen artifact SHA-256 mismatch: {actual_sha} != {card['artifact_sha256']}")

    raw_df = load_raw_dengue(verify_hash=True, verify_schema=True)
    splits = load_split_indices()
    train_idx = splits["train"]
    test_idx = splits["test"]
    if len(test_idx) != 153:
        raise ValueError(f"Expected 153 held-out test rows, got {len(test_idx)}")

    X_train = raw_df.iloc[train_idx].loc[:, list(PREDICTOR_COLUMNS)].copy()
    y_train = encode_target(raw_df.iloc[train_idx][TARGET_COLUMN]).to_numpy()
    X_test = raw_df.iloc[test_idx].loc[:, list(PREDICTOR_COLUMNS)].copy()
    y_test = encode_target(raw_df.iloc[test_idx][TARGET_COLUMN]).to_numpy()

    threshold = float(card["operating_threshold"])
    pipe = joblib.load(joblib_path)
    y_score = np.asarray(pipe.predict_proba(X_test)[:, 1], dtype=float)
    metrics = compute_binary_metrics(y_test, y_score, threshold=threshold)
    cis = _bootstrap_cis(y_test, y_score, threshold=threshold, n_boot=10000, seed=42)

    # Save anonymized test prediction audit + misclassified inspection records
    y_pred = (y_score >= threshold).astype(int)
    pred_df = X_test.copy()
    pred_df.insert(0, "split_row_index", test_idx)
    pred_df["y_true"] = y_test
    pred_df["y_score"] = np.round(y_score, 6)
    pred_df["y_pred"] = y_pred
    pred_df["outcome_type"] = np.where(
        (y_test == 1) & (y_pred == 1),
        "TP",
        np.where((y_test == 0) & (y_pred == 0), "TN", np.where((y_test == 0) & (y_pred == 1), "FP", "FN")),
    )

    eval_dir = root / "reports" / "evaluations"
    tab_dir = root / "reports" / "tables"
    fig_dir = root / "reports" / "figures"
    eval_dir.mkdir(parents=True, exist_ok=True)

    pred_df.to_csv(eval_dir / "EVAL001_test_predictions.csv", index=False)

    # Subgroup breakdown table
    sub_df = _subgroup_table(X_test, y_test, y_score, threshold=threshold)
    sub_df.to_csv(tab_dir / "TAB07_subgroup_checks.csv", index=False)

    # Cross-partition metrics reconciliation (CV vs Val vs Held-Out Test) for TUNE-GB
    tab06_s05 = pd.read_csv(tab_dir / "TAB06_tuning_before_after.csv")
    gb_row = tab06_s05[tab06_s05["tune_id"] == "TUNE-GB"].iloc[0]
    tab07b = pd.read_csv(tab_dir / "TAB07b_threshold_analysis.csv")
    gb_040 = tab07b[(tab07b["tune_id"] == "TUNE-GB") & (tab07b["threshold"] == threshold)].iloc[0]

    summary_rows = [
        {
            "partition": "5-Fold Train CV OOF (N=712, Threshold 0.40)",
            "n_samples": 712,
            "threshold": threshold,
            "accuracy": round(float(gb_040["oof_accuracy"]), 4),
            "pos_precision": np.nan,
            "pos_recall_sensitivity": round(float(gb_040["oof_sensitivity"]), 4),
            "specificity": round(float(gb_040["oof_specificity"]), 4),
            "pos_f1": round(float(gb_040["oof_f1"]), 4),
            "roc_auc": round(float(gb_row["tuned_cv_roc_auc_mean"]), 4),
            "pr_auc": np.nan,
            "brier_score": round(float(gb_row["tuned_cv_brier_mean"]), 4),
        },
        {
            "partition": "Validation Split (N=153, Threshold 0.40)",
            "n_samples": 153,
            "threshold": threshold,
            "accuracy": round(float(gb_040["val_accuracy"]), 4),
            "pos_precision": round(float(gb_040["val_tp"]) / (float(gb_040["val_tp"]) + float(gb_040["val_fp"])), 4),
            "pos_recall_sensitivity": round(float(gb_040["val_sensitivity"]), 4),
            "specificity": round(float(gb_040["val_specificity"]), 4),
            "pos_f1": round(float(gb_040["val_f1"]), 4),
            "roc_auc": round(float(gb_row["tuned_val_roc_auc"]), 4),
            "pr_auc": 0.9993,
            "brier_score": round(float(gb_row["tuned_val_brier"]), 4),
        },
        {
            "partition": "Held-Out Test Confirmation EVAL001 (N=153, Threshold 0.40)",
            "n_samples": int(metrics["n_samples"]),
            "threshold": threshold,
            "accuracy": round(float(metrics["accuracy"]), 4),
            "pos_precision": round(float(metrics["pos_precision"]), 4),
            "pos_recall_sensitivity": round(float(metrics["pos_recall_sensitivity"]), 4),
            "specificity": round(float(metrics["specificity"]), 4),
            "pos_f1": round(float(metrics["pos_f1"]), 4),
            "roc_auc": round(float(metrics["roc_auc"]), 4),
            "pr_auc": round(float(metrics["pr_auc"]), 4),
            "brier_score": round(float(metrics["brier_score"]), 4),
        },
    ]
    pd.DataFrame(summary_rows).to_csv(tab_dir / "TAB06_final_test_metrics.csv", index=False)

    # Secondary descriptive check of all 8 core baseline models on Test (never alters frozen selection)
    baseline_desc_rows: list[dict[str, Any]] = []
    for spec in load_model_catalog():
        b_pipe = build_full_pipeline(
            instantiate_estimator(spec),
            scale_numeric=spec.scale_numeric,
            include_fe=spec.include_fe,
        )
        b_pipe.fit(X_train, y_train)
        b_scores = _positive_scores(b_pipe, X_test)
        b_met = compute_binary_metrics(y_test, b_scores, threshold=0.50)
        baseline_desc_rows.append(
            {
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "family": spec.family,
                "threshold": 0.50,
                "tp": int(b_met["tp"]),
                "fp": int(b_met["fp"]),
                "fn": int(b_met["fn"]),
                "tn": int(b_met["tn"]),
                "accuracy": round(float(b_met["accuracy"]), 4),
                "sensitivity": round(float(b_met["pos_recall_sensitivity"]), 4),
                "specificity": round(float(b_met["specificity"]), 4),
                "pos_f1": round(float(b_met["pos_f1"]), 4),
                "roc_auc": round(float(b_met["roc_auc"]), 4),
                "pr_auc": round(float(b_met["pr_auc"]), 4),
                "brier_score": round(float(b_met["brier_score"]), 4),
            }
        )
    pd.DataFrame(baseline_desc_rows).sort_values("roc_auc", ascending=False).to_csv(
        tab_dir / "TAB06b_all_baselines_test_descriptive.csv", index=False
    )

    _generate_figures(y_test=y_test, y_score=y_score, threshold=threshold, metrics=metrics, fig_dir=fig_dir)

    errors_df = pred_df[pred_df["outcome_type"].isin(["FP", "FN"])].copy()
    error_records = errors_df[
        [
            "split_row_index",
            "outcome_type",
            "y_true",
            "y_score",
            "age",
            "district",
            "max_temperature_f",
            "headache_severity",
            "retro_orbital_pain",
            "muscle_pain",
            "early_appetite_loss",
            "early_fatigue",
            "early_bleeding",
            "early_abdominal_pain",
            "vomiting_per_day",
        ]
    ].to_dict(orient="records")

    payload = {
        "eval_id": "EVAL001",
        "tune_id": card["tune_id"],
        "model_version": card["model_version"],
        "artifact_sha256": actual_sha,
        "dataset_sha256": EXPECTED_RAW_SHA256,
        "split_sha256": _sha256_file(root / "reports" / "splits" / "SPLIT001.csv"),
        "operating_threshold": threshold,
        "single_shot_confirmation": True,
        "held_out_metrics": {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in metrics.items()},
        "bootstrap_95_ci_10000": cis,
        "error_cases": error_records,
    }
    (eval_dir / "EVAL001_final_test.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    out = run_final_test_evaluation()
    print(json.dumps(out, indent=2))
