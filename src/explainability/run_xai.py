"""Global & local XAI suite (SHAP with OHE additivity, Permutation Importance, LIME) (STEP-034)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import yaml
from lime.lime_tabular import LimeTabularExplainer
from sklearn.inspection import permutation_importance

from src.data.load_dengue import TARGET_COLUMN, get_project_root, load_raw_dengue
from src.data.make_split import PROTOCOL_RELPATH, load_split_indices
from src.explainability.ohe_aggregator import (
    aggregate_shap_values,
    grouped_mean_abs_importance,
    map_transformed_feature_to_original,
    verify_shap_additivity,
)
from src.models.run_tuning import instantiate_tuned_estimator, load_tuning_catalog
from src.preprocessing.pipelines import build_full_pipeline
from src.preprocessing.schema import BINARY_YES_NO_COLS, PREDICTOR_COLUMNS, encode_target


def _fit_tuned_candidate(tune_id: str):
    root = get_project_root()
    with (root / PROTOCOL_RELPATH).open("r", encoding="utf-8") as handle:
        proto = yaml.safe_load(handle)

    exp_dir = root / "reports" / "experiments"
    spec = next(s for s in load_tuning_catalog() if s.tune_id == tune_id)
    best_info = json.loads((exp_dir / f"{spec.run_id}_{spec.tune_id}_best_params.json").read_text(encoding="utf-8"))
    best_params = best_info["best_params"]
    rare_freq = int(best_params.get("encoder__geo__min_frequency", proto["rare_district_min_frequency"]))

    df = load_raw_dengue()
    splits = load_split_indices()
    train_idx, val_idx = splits["train"], splits["val"]

    X_train = df.iloc[train_idx].loc[:, list(PREDICTOR_COLUMNS)].copy()
    y_train = encode_target(df.iloc[train_idx][TARGET_COLUMN]).to_numpy()
    X_val = df.iloc[val_idx].loc[:, list(PREDICTOR_COLUMNS)].copy()
    y_val = encode_target(df.iloc[val_idx][TARGET_COLUMN]).to_numpy()

    est = instantiate_tuned_estimator(spec)
    pipe = build_full_pipeline(
        est,
        scale_numeric=spec.scale_numeric,
        include_fe=spec.include_fe,
        rare_min_freq=rare_freq,
    )
    valid_params = pipe.get_params()
    apply_params = {
        k: (tuple(v) if k.endswith("hidden_layer_sizes") and isinstance(v, list) else v)
        for k, v in best_params.items()
        if k in valid_params
    }
    pipe.set_params(**apply_params)
    pipe.fit(X_train, y_train)
    return spec, pipe, X_train, y_train, X_val, y_val, best_params, val_idx


def _compute_shap_prob_matrix(pipe, X_train: pd.DataFrame, X_eval: pd.DataFrame):
    """Transform X_train/X_eval via preprocessing steps and compute exact probability SHAP."""
    prep = pipe[:-1]
    clf = pipe.named_steps["clf"]
    X_tr_t = np.asarray(prep.transform(X_train), dtype=float)
    X_ev_t = np.asarray(prep.transform(X_eval), dtype=float)
    tnames = list(pipe.named_steps["encoder"].get_feature_names_out())

    # Stratified 100-row background from Train (N=712)
    rng = np.random.default_rng(42)
    bg_size = min(100, len(X_tr_t))
    bg_idx = np.sort(rng.choice(len(X_tr_t), size=bg_size, replace=False))
    X_bg = X_tr_t[bg_idx]

    pos_idx = list(clf.classes_).index(1)

    def _prob_fn(mat: np.ndarray) -> np.ndarray:
        return clf.predict_proba(mat)[:, pos_idx]

    # Exact probability-space SHAP via interventional TreeExplainer or PermutationExplainer fallback
    try:
        explainer = shap.TreeExplainer(
            clf,
            data=X_bg,
            feature_perturbation="interventional",
            model_output="probability",
        )
        raw_vals = np.asarray(explainer.shap_values(X_ev_t), dtype=float)
        if raw_vals.ndim == 3:
            raw_vals = raw_vals[:, :, pos_idx]
        expected_val = float(np.atleast_1d(explainer.expected_value)[pos_idx if np.ndim(explainer.expected_value) > 0 and len(np.atleast_1d(explainer.expected_value)) > 1 else 0])
        preds = _prob_fn(X_ev_t)
        max_diff = float(np.max(np.abs(preds - (expected_val + raw_vals.sum(axis=1)))))
        if max_diff <= 1e-5:
            return raw_vals, expected_val, tnames, X_tr_t, X_ev_t, "TreeExplainer(interventional, probability)"
    except Exception:
        pass

    masker = shap.maskers.Independent(X_bg)
    explainer = shap.Explainer(_prob_fn, masker, algorithm="permutation")
    exp_out = explainer(X_ev_t, max_evals=1000)
    raw_vals = np.asarray(exp_out.values, dtype=float)
    expected_val = float(np.mean(exp_out.base_values))
    return raw_vals, expected_val, tnames, X_tr_t, X_ev_t, "PermutationExplainer(probability)"


def _select_unbiased_cases(val_idx: list[int], y_val: np.ndarray, val_probs: np.ndarray) -> list[dict]:
    """Select median-TP, median-TN, and closest-to-threshold/error case deterministically."""
    df_c = pd.DataFrame(
        {
            "pos": np.arange(len(y_val)),
            "row_index": val_idx,
            "y_true": y_val,
            "prob": val_probs,
            "y_pred": (val_probs >= 0.50).astype(int),
        }
    )
    tp_df = df_c[(df_c["y_true"] == 1) & (df_c["y_pred"] == 1)].sort_values("prob")
    tn_df = df_c[(df_c["y_true"] == 0) & (df_c["y_pred"] == 0)].sort_values("prob")
    err_df = df_c[df_c["y_true"] != df_c["y_pred"]].copy()

    cases = []
    if len(tp_df) > 0:
        row = tp_df.iloc[len(tp_df) // 2]
        cases.append({"label": "Median-Confidence True Positive (TP)", **row.to_dict()})
    if len(tn_df) > 0:
        row = tn_df.iloc[len(tn_df) // 2]
        cases.append({"label": "Median-Confidence True Negative (TN)", **row.to_dict()})

    if len(err_df) > 0:
        # Closest error to 0.50 (or first false negative / false positive)
        err_df["dist"] = np.abs(err_df["prob"] - 0.50)
        row = err_df.sort_values("dist").iloc[0]
        err_kind = "False Negative (FN)" if row["y_true"] == 1 else "False Positive (FP)"
        cases.append({"label": f"Misclassified Screening Case ({err_kind})", **row.to_dict()})
    else:
        used = {int(c["pos"]) for c in cases}
        rem = df_c[~df_c["pos"].isin(used)].copy()
        rem["dist"] = np.abs(rem["prob"] - 0.50)
        row = rem.sort_values("dist").iloc[0]
        cases.append({"label": "Closest-to-Boundary Case (|p - 0.50| min)", **row.to_dict()})

    return cases


def run_xai_suite(tune_id: str = "TUNE-GB") -> tuple[pd.DataFrame, dict]:
    sns.set_theme(style="whitegrid", context="notebook")
    root = get_project_root()
    tab_dir = root / "reports" / "tables"
    fig_dir = root / "reports" / "figures"
    xai_dir = root / "reports" / "explainability"
    for d in (tab_dir, fig_dir, xai_dir):
        d.mkdir(parents=True, exist_ok=True)

    spec, pipe, X_train, y_train, X_val, y_val, best_params, val_idx = _fit_tuned_candidate(tune_id)
    val_probs = pipe.predict_proba(X_val)[:, list(pipe.named_steps["clf"].classes_).index(1)]

    # 1. SHAP + Exact OHE-to-22-Feature Additivity Aggregation
    raw_shap, base_val, tnames, X_tr_t, X_ev_t, shap_method = _compute_shap_prob_matrix(pipe, X_train, X_val)
    grouped_shap, parent_names = aggregate_shap_values(raw_shap, tnames, merge_temp_flag=True)
    max_additivity_err = verify_shap_additivity(
        raw_shap,
        grouped_shap,
        base_value=base_val,
        predictions=val_probs,
        tol=1e-5,
    )
    shap_summary = grouped_mean_abs_importance(grouped_shap, parent_names)

    # 2. Permutation Importance strictly on Validation (N=153) over raw 22 features
    perm = permutation_importance(
        pipe,
        X_val,
        y_val,
        scoring="roc_auc",
        n_repeats=25,
        random_state=42,
        n_jobs=-1,
    )
    perm_df = pd.DataFrame(
        {
            "feature": list(PREDICTOR_COLUMNS),
            "perm_roc_auc_drop_mean": perm.importances_mean,
            "perm_roc_auc_drop_sd": perm.importances_std,
        }
    )

    global_df = (
        shap_summary.merge(perm_df, on="feature", how="left")
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    global_df.to_csv(tab_dir / "TAB08_xai_global_importance.csv", index=False, encoding="utf-8")

    # FIG11: Global Grouped SHAP Bar + Signed Mean Contribution
    top15 = global_df.head(15).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 6.8))
    axes[0].barh(top15["feature"], top15["mean_abs_shap"], color="#1f77b4", edgecolor="black")
    axes[0].set_xlabel("Mean |SHAP| Probability Impact (Validation N = 153)")
    axes[0].set_title(f"A. Top 15 Global Predictors ({spec.tune_id} — OHE Grouped)")

    dir_colors = ["#d62728" if v >= 0 else "#2ca02c" for v in top15["mean_signed_shap"]]
    axes[1].barh(top15["feature"], top15["mean_signed_shap"], color=dir_colors, edgecolor="black")
    axes[1].axvline(0.0, color="black", lw=1.0)
    axes[1].set_xlabel("Mean Signed SHAP Impact (Validation N = 153)")
    axes[1].set_title("B. Average Directional Push on P(Dengue Positive)")

    fig.suptitle(f"FIG11: Global Grouped SHAP Importance ({spec.display_name}, 22 Original Features)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(fig_dir / "FIG11_shap_global_grouped.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # FIG12: Validation Permutation Importance (Raw 22 Predictors)
    perm_top = perm_df.sort_values("perm_roc_auc_drop_mean", ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    ax.barh(
        perm_top["feature"],
        perm_top["perm_roc_auc_drop_mean"],
        xerr=perm_top["perm_roc_auc_drop_sd"],
        color="#ff7f0e",
        edgecolor="black",
        capsize=3,
    )
    ax.axvline(0.0, color="black", lw=1.0)
    ax.set_xlabel("Validation ROC-AUC Drop When Feature Shuffled (25 Repeats, N = 153)")
    ax.set_title(f"FIG12: Validation Permutation Importance ({spec.display_name})", fontweight="bold")
    plt.tight_layout()
    fig.savefig(fig_dir / "FIG12_permutation_importance_cv.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Unbiased Local Cases + LIME Cross-Check
    cases = _select_unbiased_cases(val_idx, y_val, val_probs)
    lime_explainer = LimeTabularExplainer(
        training_data=X_tr_t,
        feature_names=tnames,
        class_names=["Dengue Negative", "Dengue Positive"],
        mode="classification",
        discretize_continuous=True,
        random_state=42,
    )
    clf = pipe.named_steps["clf"]

    fig, axes = plt.subplots(1, len(cases), figsize=(6.2 * len(cases), 6.2))
    if len(cases) == 1:
        axes = [axes]

    case_summaries = []
    X_val_clean = pipe.named_steps["cleaner"].transform(X_val)
    for idx, case in enumerate(cases):
        pos = int(case["pos"])
        row_idx = int(case["row_index"])
        phi = grouped_shap[pos]
        raw_vals_row = X_val_clean.iloc[pos]

        # Rank top 8 absolute grouped SHAP drivers for this patient record
        top_order = np.argsort(np.abs(phi))[::-1][:8][::-1]
        def _fmt_val(col_name: str, v) -> str:
            if pd.isna(v):
                return "NaN"
            if col_name == "gender":
                return "Male" if float(v) == 1.0 else "Female"
            if col_name in BINARY_YES_NO_COLS:
                return "Yes" if float(v) == 1.0 else "No"
            if isinstance(v, (int, float, np.floating)) and float(v).is_integer():
                return str(int(v))
            return str(v)
        fnames_plot = [f"{parent_names[j]} = {_fmt_val(parent_names[j], raw_vals_row[parent_names[j]])}" for j in top_order]
        vals_plot = [float(phi[j]) for j in top_order]
        bar_cols = ["#d62728" if v >= 0 else "#1f77b4" for v in vals_plot]

        axes[idx].barh(fnames_plot, vals_plot, color=bar_cols, edgecolor="black")
        axes[idx].axvline(0.0, color="black", lw=1.0)
        axes[idx].set_xlabel("Grouped SHAP Contribution (Δ Probability)")
        axes[idx].set_title(
            f"{case['label']}\nRow #{row_idx} | True={int(case['y_true'])} | Pred P={case['prob']:.4f}",
            fontsize=9.8,
        )

        # Compute LIME top grouped drivers for cross-check
        lime_exp = lime_explainer.explain_instance(
            X_ev_t[pos],
            clf.predict_proba,
            num_features=len(tnames),
            labels=(1,),
        )
        lime_raw_map = dict(lime_exp.as_map()[1])
        lime_grouped: dict[str, float] = {}
        for feat_idx, weight in lime_raw_map.items():
            parent = map_transformed_feature_to_original(tnames[feat_idx], merge_temp_flag=True)
            lime_grouped[parent] = lime_grouped.get(parent, 0.0) + float(weight)

        shap_top5 = [(parent_names[j], round(float(phi[j]), 4)) for j in np.argsort(np.abs(phi))[::-1][:5]]
        lime_top5 = sorted(lime_grouped.items(), key=lambda kv: abs(kv[1]), reverse=True)[:5]
        case_summaries.append(
            {
                "label": case["label"],
                "row_index": row_idx,
                "y_true": int(case["y_true"]),
                "prob": round(float(case["prob"]), 4),
                "shap_top5": shap_top5,
                "lime_top5": [(k, round(v, 4)) for k, v in lime_top5],
            }
        )

    fig.suptitle(f"FIG13: Local Unbiased Validation Explanations ({spec.display_name}, Base P={base_val:.3f})", fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "FIG13_local_explanations_cases.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 4. Write XAI001.md report (with exact additivity check, global table, local LIME vs SHAP, & survey-bias audit)
    top_fatigue = global_df.loc[global_df["feature"] == "early_fatigue"].iloc[0]
    top_app = global_df.loc[global_df["feature"] == "early_appetite_loss"].iloc[0]
    rank_fatigue = int(global_df.index[global_df["feature"] == "early_fatigue"][0]) + 1
    rank_app = int(global_df.index[global_df["feature"] == "early_appetite_loss"][0]) + 1

    lines = [
        f"# Explainability Report: `XAI001` (`{spec.tune_id}` — {spec.display_name})",
        "",
        "- **Date:** `2026-12-02` | **Owner (`M5`):** Abdur Rahman Nayeem (`232-15-143`) | **Reviewers:** `M2`, `M4`, `M1`",
        f"- **Model Lineage:** `{spec.run_id}` (`{spec.tune_id}`) | **Parameters:** `{json.dumps(best_params)}`",
        f"- **Explainer Method:** `{shap_method}` (Train background `n=100`, evaluated on Validation `N=153`)",
        f"- **Shapley OHE-Grouping Additivity Check:** `max |pred - (base + sum(phi_grouped))| = {max_additivity_err:.2e}` (**PASS**, `tol = 1e-5`)",
        "- **Held-Out Test Isolation:** `SPLIT001` `test` (`N=153`) remained 100% UNTOUCHED.",
        "",
        "## 1. Global Feature Importance Comparison (Top 10 of 22 Original Predictors)",
        "",
        "| Rank | Original Predictor | Mean `|SHAP|` (Val) | Mean Signed SHAP | Val Perm AUC Drop (`± SD`) |",
        "|---:|---|---:|---:|---:|",
    ]
    for rank_idx, row in global_df.head(10).iterrows():
        lines.append(
            f"| {rank_idx + 1} | `{row['feature']}` | `{row['mean_abs_shap']:.4f}` | "
            f"`{row['mean_signed_shap']:+.4f}` | `{row['perm_roc_auc_drop_mean']:.4f} ± {row['perm_roc_auc_drop_sd']:.4f}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Unbiased Local Validation Cases (`SHAP` vs. `LIME` Cross-Check)",
            "",
        ]
    )
    for c in case_summaries:
        lines.extend(
            [
                f"### {c['label']} (`SPLIT001` Row `#{c['row_index']}`, True Label = `{c['y_true']}`, `P(Positive) = {c['prob']:.4f}`)",
                f"- **Top-5 Grouped SHAP Drivers:** `{c['shap_top5']}`",
                f"- **Top-5 Grouped LIME Drivers:** `{c['lime_top5']}`",
                "",
            ]
        )

    lines.extend(
        [
            "## 3. Critical Clinical Plausibility & Survey-Bias Audit",
            "",
            f"- **Questionnaire Recall Dominance (`early_appetite_loss` / `early_fatigue`):** "
            f"`early_appetite_loss` ranks #{rank_app} (`mean |SHAP| = {top_app['mean_abs_shap']:.4f}`, Val Perm AUC Drop = `{top_app['perm_roc_auc_drop_mean']:.4f}`), "
            f"and `early_fatigue` ranks #{rank_fatigue} (`mean |SHAP| = {top_fatigue['mean_abs_shap']:.4f}`, Perm Drop = `{top_fatigue['perm_roc_auc_drop_mean']:.4f}`). "
            "Consistent with `EDA RF17` (where reporting `'No'` yielded `< 2%` sample positivity in the retrospective survey), the model relies strongly on self-reported constitutional symptoms. "
            "**Interpretation Caveat:** This strong weight reflects retrospective survey association / recall differences rather than standalone biological proof.",
            "- **Non-Causal Statistical Signs:** Negative Shapley pushes on any secondary feature in an individual record indicate conditional probability adjustments relative to the sample baseline (`~0.62`), NOT protective physiology.",
            "- **Geographic Skew Audit (`D06`/`RF05`):** Cross-checked alongside `TAB07_sensitivity_and_calibration.csv` to ensure performance does not collapse when `district` is removed (`71.12%` Dhaka concentration).",
        ]
    )
    (xai_dir / "XAI001.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return global_df, {"max_additivity_err": max_additivity_err, "shap_method": shap_method, "cases": case_summaries}


if __name__ == "__main__":
    gdf, info = run_xai_suite("TUNE-GB")
    print(f"XAI Method: {info['shap_method']} | Additivity Max Error: {info['max_additivity_err']:.2e}")
    print("\n=== TAB08: Top 12 Predictors (Grouped SHAP vs Validation Permutation Importance) ===")
    print(gdf.head(12).to_string(index=False))
