"""Consolidate before/after tuning plots, OOF/Val calibration, sensitivity checks & threshold audit (STEP-032)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import yaml
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.model_selection import StratifiedKFold

from src.data.load_dengue import TARGET_COLUMN, get_project_root, load_raw_dengue
from src.data.make_split import PROTOCOL_RELPATH, load_split_indices
from src.evaluation.metrics import compute_binary_metrics
from src.models.run_baseline import _positive_scores
from src.models.run_tuning import instantiate_tuned_estimator, load_tuning_catalog
from src.preprocessing.pipelines import build_full_pipeline
from src.preprocessing.schema import PREDICTOR_COLUMNS, TEMP_MAX_F, TEMP_MIN_F, encode_target


def _plot_tuning_before_after(comp_df: pd.DataFrame, fig_dir: Path) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    df_p = comp_df.copy()
    x = np.arange(len(df_p))
    w = 0.34

    fig, axes = plt.subplots(1, 2, figsize=(14.8, 5.8))

    # Panel A: 5-Fold Train CV ROC-AUC (Before vs After)
    b_auc = df_p["base_cv_roc_auc_mean"].to_numpy()
    t_auc = df_p["tuned_cv_roc_auc_mean"].to_numpy()
    axes[0].bar(x - w / 2, b_auc, width=w, label="Baseline CV ROC-AUC", color="#7f7f7f", edgecolor="black")
    axes[0].bar(x + w / 2, t_auc, width=w, label="Tuned CV ROC-AUC", color="#1f77b4", edgecolor="black")
    for xi, bv, tv in zip(x, b_auc, t_auc):
        axes[0].text(xi - w / 2, bv + 0.0008, f"{bv:.4f}", ha="center", va="bottom", fontsize=8.5)
        axes[0].text(xi + w / 2, tv + 0.0008, f"{tv:.4f}", ha="center", va="bottom", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df_p["tune_id"], fontsize=10)
    axes[0].set_ylim(0.975, 1.003)
    axes[0].set_ylabel("5-Fold Stratified Train CV ROC-AUC")
    axes[0].set_title("A. Train CV ROC-AUC: Baseline vs Tuned (N = 712)")
    axes[0].legend(loc="lower left", frameon=True)

    # Panel B: Validation Brier Calibration Error (Lower is Better)
    b_brier = df_p["base_cv_brier_mean"].to_numpy()
    t_brier = df_p["tuned_val_brier"].to_numpy()
    axes[1].bar(x - w / 2, b_brier, width=w, label="Baseline CV Brier", color="#ff9896", edgecolor="black")
    axes[1].bar(x + w / 2, t_brier, width=w, label="Tuned Val Brier (N=153)", color="#2ca02c", edgecolor="black")
    for xi, bv, tv in zip(x, b_brier, t_brier):
        axes[1].text(xi - w / 2, bv + 0.0008, f"{bv:.4f}", ha="center", va="bottom", fontsize=8.5)
        axes[1].text(xi + w / 2, tv + 0.0008, f"{tv:.4f}", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(df_p["tune_id"], fontsize=10)
    axes[1].set_ylim(0.0, max(float(b_brier.max()), float(t_brier.max())) * 1.25)
    axes[1].set_ylabel("Brier Score (Lower = Better Calibrated)")
    axes[1].set_title("B. Probability Calibration Error (Brier Score)")
    axes[1].legend(loc="upper left", frameon=True)

    fig.suptitle("FIG09: Hyperparameter Tuning Before vs After Comparison (4 Families)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(fig_dir / "FIG09_tuning_before_after.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_sensitivity_and_calibration() -> tuple[pd.DataFrame, pd.DataFrame]:
    root = get_project_root()
    with (root / PROTOCOL_RELPATH).open("r", encoding="utf-8") as handle:
        proto = yaml.safe_load(handle)

    tab_dir = root / "reports" / "tables"
    exp_dir = root / "reports" / "experiments"
    fig_dir = root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    comp_df = pd.read_csv(tab_dir / "TAB06_tuning_before_after.csv")
    oof_df = pd.read_csv(exp_dir / "tuned_oof_predictions.csv")
    val_df = pd.read_csv(exp_dir / "tuned_val_predictions.csv")

    _plot_tuning_before_after(comp_df, fig_dir)

    df = load_raw_dengue()
    splits = load_split_indices()
    train_idx = np.asarray(splits["train"], dtype=int)
    X_train_full = df.iloc[train_idx].loc[:, list(PREDICTOR_COLUMNS)].copy()
    y_train_full = encode_target(df.iloc[train_idx][TARGET_COLUMN]).to_numpy()

    # Clean-row mask inside Train (exclude 14 dirty temperature rows & fever_days == 0 rows)
    temp_num = pd.to_numeric(X_train_full["max_temperature_f"], errors="coerce")
    clean_mask = (
        temp_num.notna()
        & (temp_num >= TEMP_MIN_F)
        & (temp_num <= TEMP_MAX_F)
        & (pd.to_numeric(X_train_full["fever_days"], errors="coerce") > 0)
    ).to_numpy()

    cv = StratifiedKFold(
        n_splits=int(proto["cv"]["n_splits"]),
        shuffle=bool(proto["cv"]["shuffle"]),
        random_state=int(proto["cv"]["random_state"]),
    )

    specs = load_tuning_catalog()
    sens_rows = []
    thresh_rows = []

    y_oof = oof_df["y_train"].to_numpy()
    y_val = val_df["y_val"].to_numpy()

    for spec in specs:
        best_info = json.loads((exp_dir / f"{spec.run_id}_{spec.tune_id}_best_params.json").read_text(encoding="utf-8"))
        best_params = best_info["best_params"]
        rare_freq = int(best_params.get("encoder__geo__min_frequency", proto["rare_district_min_frequency"]))

        # Build tuned pipeline variant helper
        def _build_tuned_pipe(include_district: bool = True):
            est = instantiate_tuned_estimator(spec)
            pipe = build_full_pipeline(
                est,
                scale_numeric=spec.scale_numeric,
                include_fe=spec.include_fe,
                rare_min_freq=rare_freq,
                include_district=include_district,
            )
            valid_params = pipe.get_params()
            apply_params = {
                k: (tuple(v) if k.endswith("hidden_layer_sizes") and isinstance(v, list) else v)
                for k, v in best_params.items()
                if k in valid_params
            }
            pipe.set_params(**apply_params)
            return pipe

        # 1. Standard Set A CV OOF (reference)
        oof_scores = oof_df[spec.tune_id].to_numpy()
        val_scores = val_df[spec.tune_id].to_numpy()
        ref_oof_m = compute_binary_metrics(y_oof, oof_scores, threshold=0.50)

        # 2. Sensitivity A: Exclude 'district' OHE (check Dhaka 71% skew effect)
        nodist_scores = np.zeros(len(X_train_full), dtype=float)
        nodist_aucs = []
        for tr_pos, va_pos in cv.split(X_train_full, y_train_full):
            p = _build_tuned_pipe(include_district=False)
            p.fit(X_train_full.iloc[tr_pos], y_train_full[tr_pos])
            s = _positive_scores(p, X_train_full.iloc[va_pos])
            nodist_scores[va_pos] = s
            nodist_aucs.append(compute_binary_metrics(y_train_full[va_pos], s)["roc_auc"])
        nodist_m = compute_binary_metrics(y_train_full, nodist_scores, threshold=0.50)

        # 3. Sensitivity B: Exclude dirty temperature & zero fever_days rows strictly inside Train
        X_clean = X_train_full.iloc[clean_mask].reset_index(drop=True)
        y_clean = y_train_full[clean_mask]
        clean_scores = np.zeros(len(X_clean), dtype=float)
        for tr_pos, va_pos in cv.split(X_clean, y_clean):
            p = _build_tuned_pipe(include_district=True)
            p.fit(X_clean.iloc[tr_pos], y_clean[tr_pos])
            clean_scores[va_pos] = _positive_scores(p, X_clean.iloc[va_pos])
        clean_m = compute_binary_metrics(y_clean, clean_scores, threshold=0.50)

        # 4. Fold-local Isotonic vs Sigmoid Calibration check inside Train CV
        iso_oof = np.zeros(len(X_train_full), dtype=float)
        for tr_pos, va_pos in cv.split(X_train_full, y_train_full):
            base_p = _build_tuned_pipe(include_district=True)
            cal = CalibratedClassifierCV(estimator=clone(base_p), method="isotonic", cv=3, ensemble=False)
            cal.fit(X_train_full.iloc[tr_pos], y_train_full[tr_pos])
            pos_idx = list(cal.classes_).index(1)
            iso_oof[va_pos] = cal.predict_proba(X_train_full.iloc[va_pos])[:, pos_idx]
        iso_m = compute_binary_metrics(y_train_full, iso_oof, threshold=0.50)

        sens_rows.append(
            {
                "tune_id": spec.tune_id,
                "display_name": spec.display_name,
                "n_train": len(X_train_full),
                "n_clean_train": len(X_clean),
                "oof_acc_canonical": round(float(ref_oof_m["accuracy"]), 4),
                "oof_roc_auc_canonical": round(float(ref_oof_m["roc_auc"]), 4),
                "oof_brier_canonical": round(float(ref_oof_m["brier_score"]), 4),
                "oof_brier_isotonic_cv": round(float(iso_m["brier_score"]), 4),
                "oof_roc_auc_no_district": round(float(nodist_m["roc_auc"]), 4),
                "delta_auc_no_district": round(float(nodist_m["roc_auc"] - ref_oof_m["roc_auc"]), 4),
                "oof_acc_no_district": round(float(nodist_m["accuracy"]), 4),
                "oof_roc_auc_clean_rows_only": round(float(clean_m["roc_auc"]), 4),
                "delta_auc_clean_rows": round(float(clean_m["roc_auc"] - ref_oof_m["roc_auc"]), 4),
                "oof_acc_clean_rows_only": round(float(clean_m["accuracy"]), 4),
            }
        )

        # 5. Operating threshold trade-off audit (Train OOF & Validation)
        for thr in [0.40, 0.45, 0.50, 0.55]:
            om = compute_binary_metrics(y_oof, oof_scores, threshold=thr)
            vm = compute_binary_metrics(y_val, val_scores, threshold=thr)
            thresh_rows.append(
                {
                    "tune_id": spec.tune_id,
                    "threshold": thr,
                    "oof_accuracy": round(float(om["accuracy"]), 4),
                    "oof_sensitivity": round(float(om["pos_recall_sensitivity"]), 4),
                    "oof_specificity": round(float(om["specificity"]), 4),
                    "oof_f1": round(float(om["pos_f1"]), 4),
                    "val_accuracy": round(float(vm["accuracy"]), 4),
                    "val_sensitivity": round(float(vm["pos_recall_sensitivity"]), 4),
                    "val_specificity": round(float(vm["specificity"]), 4),
                    "val_f1": round(float(vm["pos_f1"]), 4),
                    "val_tp": vm["tp"],
                    "val_fp": vm["fp"],
                    "val_fn": vm["fn"],
                    "val_tn": vm["tn"],
                }
            )

    sens_df = pd.DataFrame(sens_rows)
    thresh_df = pd.DataFrame(thresh_rows)
    sens_df.to_csv(tab_dir / "TAB07_sensitivity_and_calibration.csv", index=False, encoding="utf-8")
    thresh_df.to_csv(tab_dir / "TAB07b_threshold_analysis.csv", index=False, encoding="utf-8")

    # Plot FIG10: Reliability Curves (OOF + Val) + Sensitivity Delta Comparison
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.0))
    colors = ["#1f77b4", "#2ca02c", "#d62728", "#9467bd"]

    # Panel A: Reliability Diagrams on Validation (N=153) & OOF (N=712)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1.1, label="Perfect Calibration")
    for idx, spec in enumerate(specs):
        p_oof = oof_df[spec.tune_id].to_numpy()
        prob_true, prob_pred = calibration_curve(y_oof, p_oof, n_bins=8, strategy="uniform")
        brier_val = float(comp_df.loc[comp_df["tune_id"] == spec.tune_id, "tuned_val_brier"].iloc[0])
        brier_oof = float(sens_df.loc[sens_df["tune_id"] == spec.tune_id, "oof_brier_canonical"].iloc[0])
        axes[0].plot(
            prob_pred,
            prob_true,
            marker="o",
            lw=1.8,
            color=colors[idx % len(colors)],
            label=f"{spec.tune_id} (OOF Brier={brier_oof:.4f}, Val={brier_val:.4f})",
        )
    axes[0].set_xlabel("Mean Predicted Probability (Dengue Positive)")
    axes[0].set_ylabel("Observed Fraction of Positives")
    axes[0].set_title("A. Train 5-Fold OOF Probability Reliability (N = 712)")
    axes[0].legend(loc="upper left", fontsize=8.4)

    # Panel B: Sensitivity Check (Canonical Set A vs No-District vs Clean-Only Rows)
    x = np.arange(len(sens_df))
    w = 0.25
    axes[1].bar(x - w, sens_df["oof_roc_auc_canonical"], width=w, label="Canonical Set A (N=712)", color="#1f77b4", edgecolor="black")
    axes[1].bar(x, sens_df["oof_roc_auc_no_district"], width=w, label="Excluding District (Dhaka Bias Test)", color="#ff7f0e", edgecolor="black")
    axes[1].bar(x + w, sens_df["oof_roc_auc_clean_rows_only"], width=w, label=f"Clean Numeric Rows Only (N={sens_df['n_clean_train'].iloc[0]})", color="#2ca02c", edgecolor="black")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sens_df["tune_id"], fontsize=10)
    axes[1].set_ylim(0.975, 1.002)
    axes[1].set_ylabel("Train 5-Fold OOF ROC-AUC")
    axes[1].set_title("B. Geographic & Dirty-Row Sensitivity Checks (Train Only)")
    axes[1].legend(loc="lower left", fontsize=8.4)

    fig.suptitle("FIG10: Calibration Reliability & Sensitivity Audit (Held-Out Test N=153 Locked)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(fig_dir / "FIG10_cv_calibration_and_sensitivity.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    return sens_df, thresh_df


if __name__ == "__main__":
    s_df, t_df = run_sensitivity_and_calibration()
    print("=== TAB07: Sensitivity & Calibration Summary ===")
    print(s_df.to_string(index=False))
    print("\n=== TAB07b: Operating Threshold Sweep (Val N=153 & OOF N=712) ===")
    print(t_df.to_string(index=False))
