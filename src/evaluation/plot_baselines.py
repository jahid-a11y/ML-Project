"""Generate baseline CV comparison and Validation ROC/PR curves (STEP-027)."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from src.data.load_dengue import get_project_root


def generate_baseline_figures() -> None:
    root = get_project_root()
    sns.set_theme(style="whitegrid", context="notebook")

    cv_df = pd.read_csv(root / "reports" / "tables" / "TAB04_baseline_cv_results.csv")
    val_df = pd.read_csv(root / "reports" / "tables" / "TAB05_baseline_val_results.csv")
    val_preds = pd.read_csv(root / "reports" / "experiments" / "baseline_val_predictions.csv")
    fig_dir = root / "reports" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # FIG07: Train 5-Fold CV comparison across all models
    plot_df = cv_df.sort_values("roc_auc_mean", ascending=True)
    y_pos = np.arange(len(plot_df))
    height = 0.20

    fig, ax = plt.subplots(figsize=(13.5, 7.2))
    metrics = [
        ("roc_auc_mean", "ROC-AUC", "#1f77b4"),
        ("pos_f1_mean", "Dengue F1", "#2ca02c"),
        ("pos_recall_sensitivity_mean", "Sensitivity (Recall)", "#d62728"),
        ("specificity_mean", "Specificity", "#ff7f0e"),
    ]
    for offset_idx, (col, label, color) in enumerate(metrics):
        shift = (offset_idx - 1.5) * height
        ax.barh(y_pos + shift, plot_df[col], height=height, label=label, color=color, edgecolor="black", linewidth=0.6)

    labels = [f"{r['display_name']} ({r['family']})" for _, r in plot_df.iterrows()]
    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=9.5)
    ax.set_xlim(0.85, 1.01)
    ax.set_xlabel("5-Fold Stratified Train CV Score (N = 712)")
    ax.set_title("FIG07: Baseline Comparison Across 8 Core Models / 6 Algorithm Families (Train CV)", fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, frameon=True)
    plt.tight_layout()
    fig.savefig(fig_dir / "FIG07_baseline_cv_comparison.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # FIG08: Validation Split (N=153) ROC & Precision-Recall Curves
    y_val = val_preds["y_val"].to_numpy()
    cmap = plt.get_cmap("tab10")

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.5))
    ordered_ids = val_df["model_id"].tolist()
    name_map = dict(zip(val_df["model_id"], val_df["display_name"]))

    for idx, mid in enumerate(ordered_ids):
        scores = val_preds[mid].to_numpy()
        fpr, tpr, _ = roc_curve(y_val, scores)
        roc_val = roc_auc_score(y_val, scores)
        prec, rec, _ = precision_recall_curve(y_val, scores)
        ap_val = average_precision_score(y_val, scores)
        color = cmap(idx % 10)
        axes[0].plot(fpr, tpr, lw=1.8, color=color, label=f"{name_map[mid]} (AUC={roc_val:.3f})")
        axes[1].plot(rec, prec, lw=1.8, color=color, label=f"{name_map[mid]} (AP={ap_val:.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.6)
    axes[0].set_xlabel("False Positive Rate (1 - Specificity)")
    axes[0].set_ylabel("True Positive Rate (Sensitivity)")
    axes[0].set_title("A. Validation ROC Curves (N = 153)")
    axes[0].legend(loc="lower right", fontsize=8.2)

    baseline_prev = float(y_val.mean())
    axes[1].axhline(baseline_prev, color="black", linestyle="--", lw=1.0, alpha=0.6, label=f"Prevalence ({baseline_prev:.3f})")
    axes[1].set_xlabel("Dengue Positive Recall (Sensitivity)")
    axes[1].set_ylabel("Dengue Positive Precision")
    axes[1].set_title("B. Validation Precision-Recall Curves (N = 153)")
    axes[1].legend(loc="lower left", fontsize=8.2)

    fig.suptitle("FIG08: Baseline Validation Discrimination Curves (Test Partition Remains Locked)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(fig_dir / "FIG08_baseline_val_roc_pr.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved FIG07_baseline_cv_comparison.png and FIG08_baseline_val_roc_pr.png")


if __name__ == "__main__":
    generate_baseline_figures()
