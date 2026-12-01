"""Unified baseline runner across 8+ models / 6 families on Train CV and Val split (STEP-020-026)."""

from __future__ import annotations

import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

from src.data.load_dengue import EXPECTED_RAW_SHA256, TARGET_COLUMN, get_project_root, load_raw_dengue
from src.data.make_split import PROTOCOL_RELPATH, load_split_indices
from src.evaluation.metrics import compute_binary_metrics
from src.models.catalog import ModelSpec, instantiate_estimator, load_model_catalog
from src.preprocessing.pipelines import build_full_pipeline
from src.preprocessing.schema import PREDICTOR_COLUMNS, encode_target


def _git_head_short(root: Path) -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=root, text=True).strip()
        return out
    except Exception:
        return "UNKNOWN"


def _positive_scores(fitted_pipe, X_eval: pd.DataFrame) -> np.ndarray:
    clf = fitted_pipe.named_steps["clf"]
    if hasattr(fitted_pipe, "predict_proba"):
        classes = list(clf.classes_)
        if 1 not in classes:
            raise ValueError(f"Positive class 1 absent in estimator classes_: {classes}")
        pos_idx = classes.index(1)
        return np.asarray(fitted_pipe.predict_proba(X_eval)[:, pos_idx], dtype=float)
    if hasattr(fitted_pipe, "decision_function"):
        scores = np.asarray(fitted_pipe.decision_function(X_eval), dtype=float)
        return 1.0 / (1.0 + np.exp(-scores))
    raise TypeError(f"Estimator {type(clf)} provides neither predict_proba nor decision_function.")


def _write_run_markdown(
    out_dir: Path,
    *,
    spec: ModelSpec,
    git_rev: str,
    cv_summary: dict[str, float],
    val_metrics: dict[str, float | int],
    runtime_sec: float,
    warning_msgs: list[str],
    extra_notes: str,
) -> None:
    lines = [
        f"# Experiment Record: {spec.run_id} (`{spec.model_id}`)",
        "",
        f"- **Estimator:** `{spec.display_name}` (`{spec.estimator_class}`)",
        f"- **Family:** `{spec.family}` | **Core Course Model:** `{spec.core_required}`",
        f"- **Owner / Reviewer:** {spec.owner} / {spec.reviewer}",
        f"- **Data (`DS001`) SHA-256:** `{EXPECTED_RAW_SHA256}`",
        f"- **Git Revision:** `{git_rev}` | **Config SHA-256:** `{spec.config_sha256[:16]}...`",
        f"- **Preprocessing:** `Set A (22 base + temp_missing_flag)` | `scale_numeric={spec.scale_numeric}`",
        f"- **Explicit Parameters:** `{spec.params}`",
        f"- **Runtime (5-fold CV + Val fit):** `{runtime_sec:.2f} s`",
        f"- **Extra Convergence / Estimator Notes:** {extra_notes or 'None'}",
        f"- **Warnings Captured ({len(warning_msgs)}):** {warning_msgs if warning_msgs else 'None'}",
        "",
        "## Training 5-Fold CV (`N = 712`) vs Validation Split (`N = 153`, `threshold = 0.50`)",
        "",
        "| Metric | Train 5-Fold CV Mean ± SD | Validation Split (`N=153`) |",
        "|---|---:|---:|",
    ]
    for metric_key, label in [
        ("accuracy", "Accuracy"),
        ("pos_precision", "Dengue Precision"),
        ("pos_recall_sensitivity", "Dengue Recall / Sensitivity"),
        ("specificity", "Specificity"),
        ("pos_f1", "Dengue F1"),
        ("macro_f1", "Macro F1"),
        ("roc_auc", "ROC-AUC"),
        ("pr_auc", "PR-AUC"),
        ("brier_score", "Brier Score"),
    ]:
        mean_v = cv_summary[f"{metric_key}_mean"]
        sd_v = cv_summary[f"{metric_key}_sd"]
        val_v = float(val_metrics[metric_key])
        lines.append(f"| {label} | `{mean_v:.4f} ± {sd_v:.4f}` | `{val_v:.4f}` |")

    lines.extend(
        [
            "",
            f"- **Validation Confusion Matrix (`N=153`):** `TP={val_metrics['tp']}`, `FP={val_metrics['fp']}`, `FN={val_metrics['fn']}`, `TN={val_metrics['tn']}`",
            "- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`",
        ]
    )
    (out_dir / f"{spec.run_id}_{spec.model_id}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all_baselines() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute all registered baseline models on Train CV (N=712) and Validation (N=153)."""
    root = get_project_root()
    with (root / PROTOCOL_RELPATH).open("r", encoding="utf-8") as handle:
        proto = yaml.safe_load(handle)

    df = load_raw_dengue()
    splits = load_split_indices()
    train_idx, val_idx = splits["train"], splits["val"]

    X_train = df.iloc[train_idx].loc[:, list(PREDICTOR_COLUMNS)].copy()
    y_train = encode_target(df.iloc[train_idx][TARGET_COLUMN]).to_numpy()
    X_val = df.iloc[val_idx].loc[:, list(PREDICTOR_COLUMNS)].copy()
    y_val = encode_target(df.iloc[val_idx][TARGET_COLUMN]).to_numpy()

    cv = StratifiedKFold(
        n_splits=int(proto["cv"]["n_splits"]),
        shuffle=bool(proto["cv"]["shuffle"]),
        random_state=int(proto["cv"]["random_state"]),
    )
    threshold = float(proto["default_threshold"])
    rare_freq = int(proto["rare_district_min_frequency"])
    git_rev = _git_head_short(root)

    specs = load_model_catalog()
    exp_dir = root / "reports" / "experiments"
    tab_dir = root / "reports" / "tables"
    reg_dir = root / "models" / "registry"
    for d in (exp_dir, tab_dir, reg_dir):
        d.mkdir(parents=True, exist_ok=True)

    cv_rows = []
    val_rows = []
    reg_rows = []
    oof_df = pd.DataFrame({"row_index": train_idx, "y_train": y_train})
    val_pred_df = pd.DataFrame({"row_index": val_idx, "y_val": y_val})

    metric_keys = [
        "accuracy",
        "pos_precision",
        "pos_recall_sensitivity",
        "specificity",
        "pos_f1",
        "macro_f1",
        "roc_auc",
        "pr_auc",
        "brier_score",
    ]

    for spec in specs:
        t0 = time.perf_counter()
        oof_scores = np.zeros(len(X_train), dtype=float)
        fold_metrics_list = []
        captured_warnings: list[str] = []

        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")

            # 1. Strictly fold-local 5-fold CV inside Train (N=712)
            for tr_pos, va_pos in cv.split(X_train, y_train):
                X_tr_f = X_train.iloc[tr_pos]
                y_tr_f = y_train[tr_pos]
                X_va_f = X_train.iloc[va_pos]
                y_va_f = y_train[va_pos]

                est = instantiate_estimator(spec)
                pipe = build_full_pipeline(
                    est,
                    scale_numeric=spec.scale_numeric,
                    include_fe=spec.include_fe,
                    rare_min_freq=rare_freq,
                )
                pipe.fit(X_tr_f, y_tr_f)
                scores_f = _positive_scores(pipe, X_va_f)
                oof_scores[va_pos] = scores_f
                fold_metrics_list.append(compute_binary_metrics(y_va_f, scores_f, threshold=threshold))

            # 2. Fit full Train (N=712) once and evaluate on untouched Validation (N=153)
            full_est = instantiate_estimator(spec)
            full_pipe = build_full_pipeline(
                full_est,
                scale_numeric=spec.scale_numeric,
                include_fe=spec.include_fe,
                rare_min_freq=rare_freq,
            )
            full_pipe.fit(X_train, y_train)
            val_scores = _positive_scores(full_pipe, X_val)
            val_metrics = compute_binary_metrics(y_val, val_scores, threshold=threshold)

            for w in wlist:
                msg = f"{w.category.__name__}: {w.message}"
                if msg not in captured_warnings:
                    captured_warnings.append(msg)

        runtime_sec = time.perf_counter() - t0
        extra_notes = ""
        clf_fitted = full_pipe.named_steps["clf"]
        if hasattr(clf_fitted, "n_iter_"):
            extra_notes = f"n_iter_={clf_fitted.n_iter_}"

        cv_summary: dict[str, float] = {}
        for k in metric_keys:
            vals = [float(fm[k]) for fm in fold_metrics_list]
            cv_summary[f"{k}_mean"] = float(np.mean(vals))
            cv_summary[f"{k}_sd"] = float(np.std(vals))

        oof_df[spec.model_id] = oof_scores
        val_pred_df[spec.model_id] = val_scores

        cv_rows.append(
            {
                "run_id": spec.run_id,
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "family": spec.family,
                "core_required": spec.core_required,
                "scale_numeric": spec.scale_numeric,
                "n_train": len(X_train),
                "cv_folds": int(proto["cv"]["n_splits"]),
                "runtime_sec": round(runtime_sec, 3),
                "warnings_count": len(captured_warnings),
                **{k: round(v, 4) for k, v in cv_summary.items()},
            }
        )

        val_rows.append(
            {
                "run_id": spec.run_id,
                "model_id": spec.model_id,
                "display_name": spec.display_name,
                "family": spec.family,
                "core_required": spec.core_required,
                "n_val": int(val_metrics["n_samples"]),
                "threshold": float(val_metrics["threshold"]),
                "tp": int(val_metrics["tp"]),
                "fp": int(val_metrics["fp"]),
                "fn": int(val_metrics["fn"]),
                "tn": int(val_metrics["tn"]),
                **{k: round(float(val_metrics[k]), 4) for k in metric_keys},
            }
        )

        reg_rows.append(
            {
                "model_id": spec.model_id,
                "run_id": spec.run_id,
                "display_name": spec.display_name,
                "family": spec.family,
                "core_required": spec.core_required,
                "owner": spec.owner,
                "scale_numeric": spec.scale_numeric,
                "include_fe": spec.include_fe,
                "config_path": spec.config_path.relative_to(root).as_posix(),
                "config_sha256": spec.config_sha256,
                "cv_roc_auc_mean": round(cv_summary["roc_auc_mean"], 4),
                "val_roc_auc": round(float(val_metrics["roc_auc"]), 4),
                "status": "Baseline Evaluated (CV+Val)",
            }
        )

        _write_run_markdown(
            exp_dir,
            spec=spec,
            git_rev=git_rev,
            cv_summary=cv_summary,
            val_metrics=val_metrics,
            runtime_sec=runtime_sec,
            warning_msgs=captured_warnings,
            extra_notes=extra_notes,
        )

    cv_df = pd.DataFrame(cv_rows).sort_values("roc_auc_mean", ascending=False).reset_index(drop=True)
    val_df = pd.DataFrame(val_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    reg_df = pd.DataFrame(reg_rows)

    cv_df.to_csv(tab_dir / "TAB04_baseline_cv_results.csv", index=False, encoding="utf-8")
    val_df.to_csv(tab_dir / "TAB05_baseline_val_results.csv", index=False, encoding="utf-8")
    oof_df.to_csv(exp_dir / "baseline_oof_predictions.csv", index=False, encoding="utf-8")
    val_pred_df.to_csv(exp_dir / "baseline_val_predictions.csv", index=False, encoding="utf-8")
    reg_df.to_csv(reg_dir / "model_registry.csv", index=False, encoding="utf-8")

    return cv_df, val_df


if __name__ == "__main__":
    print(f"Python: {sys.version.split()[0]}")
    cv_res, val_res = run_all_baselines()
    print("\n=== TAB04: Train 5-Fold CV Results (N=712) ===")
    print(cv_res[["model_id", "family", "accuracy_mean", "pos_recall_sensitivity_mean", "specificity_mean", "pos_f1_mean", "roc_auc_mean"]].to_string(index=False))
    print("\n=== TAB05: Validation Split Results (N=153, Test Locked) ===")
    print(val_res[["model_id", "tp", "fp", "fn", "tn", "accuracy", "pos_recall_sensitivity", "specificity", "pos_f1", "roc_auc"]].to_string(index=False))
