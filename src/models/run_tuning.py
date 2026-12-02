"""Preregistered hyperparameter tuning runner preserving all CV trials (STEP-029-032)."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import json
import time
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold

from src.data.load_dengue import EXPECTED_RAW_SHA256, TARGET_COLUMN, get_project_root, load_raw_dengue
from src.data.make_split import PROTOCOL_RELPATH, load_split_indices
from src.evaluation.metrics import compute_binary_metrics
from src.models.run_baseline import _git_head_short, _positive_scores
from src.preprocessing.pipelines import build_full_pipeline
from src.preprocessing.schema import PREDICTOR_COLUMNS, encode_target


@dataclass(frozen=True)
class TuneSpec:
    tune_id: str
    run_id: str
    baseline_model_id: str
    display_name: str
    family: str
    owner: str
    reviewer: str
    estimator_class: str
    wrapped_estimator_class: str | None
    scale_numeric: bool
    include_fe: bool
    base_params: dict[str, Any]
    wrapped_base_params: dict[str, Any]
    search_type: str
    n_iter: int | None
    refit_metric: str
    param_space: dict[str, list[Any]]
    config_path: Path
    config_sha256: str


def _import_class(dotted_name: str) -> Any:
    mod_name, cls_name = dotted_name.rsplit(".", 1)
    return getattr(importlib.import_module(mod_name), cls_name)


def load_tuning_catalog(configs_dir: Path | None = None) -> list[TuneSpec]:
    """Load all TUNE*.yaml specs in deterministic sorted order."""
    root = get_project_root()
    target_dir = Path(configs_dir) if configs_dir is not None else root / "src" / "configs"
    specs: list[TuneSpec] = []
    for path in sorted(target_dir.glob("TUNE*.yaml")):
        raw_bytes = path.read_bytes()
        data = yaml.safe_load(raw_bytes.decode("utf-8"))
        param_space = {}
        for k, vals in data["param_space"].items():
            if k.endswith("hidden_layer_sizes"):
                param_space[k] = [tuple(v) if isinstance(v, list) else v for v in vals]
            else:
                param_space[k] = list(vals)

        specs.append(
            TuneSpec(
                tune_id=str(data["tune_id"]),
                run_id=str(data["run_id"]),
                baseline_model_id=str(data["baseline_model_id"]),
                display_name=str(data["display_name"]),
                family=str(data["family"]),
                owner=str(data["owner"]),
                reviewer=str(data["reviewer"]),
                estimator_class=str(data["estimator_class"]),
                wrapped_estimator_class=data.get("wrapped_estimator_class"),
                scale_numeric=bool(data["scale_numeric"]),
                include_fe=bool(data.get("include_fe", False)),
                base_params=dict(data.get("base_params", {})),
                wrapped_base_params=dict(data.get("wrapped_base_params", {})),
                search_type=str(data["search_type"]).lower(),
                n_iter=int(data["n_iter"]) if data.get("n_iter") is not None else None,
                refit_metric=str(data.get("refit_metric", "roc_auc")),
                param_space=param_space,
                config_path=path,
                config_sha256=hashlib.sha256(raw_bytes).hexdigest(),
            )
        )
    if not specs:
        raise FileNotFoundError(f"No TUNE*.yaml configs found in {target_dir}")
    return specs


def instantiate_tuned_estimator(spec: TuneSpec) -> Any:
    """Instantiate base estimator (and optional CalibratedClassifierCV wrapper)."""
    cls = _import_class(spec.estimator_class)
    if spec.wrapped_estimator_class:
        inner_cls = _import_class(spec.wrapped_estimator_class)
        inner = inner_cls(**spec.wrapped_base_params)
        return cls(estimator=inner, **spec.base_params)
    return cls(**spec.base_params)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj


def _boundary_hits(best_params: dict[str, Any], param_space: dict[str, list[Any]]) -> list[str]:
    hits = []
    for k, best_v in best_params.items():
        space = param_space.get(k, [])
        numeric_vals = [x for x in space if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if len(numeric_vals) >= 3 and isinstance(best_v, (int, float)) and not isinstance(best_v, bool):
            lo, hi = min(numeric_vals), max(numeric_vals)
            if best_v == lo:
                hits.append(f"{k}={best_v} (lower bound)")
            elif best_v == hi:
                hits.append(f"{k}={best_v} (upper bound)")
    return hits


def _write_tune_markdown(
    out_dir: Path,
    *,
    spec: TuneSpec,
    git_rev: str,
    n_trials: int,
    best_params: dict[str, Any],
    best_search_auc: float,
    best_train_auc: float,
    worst_search_auc: float,
    boundary_hits: list[str],
    base_cv_row: pd.Series,
    tuned_cv_summary: dict[str, float],
    base_val_row: pd.Series,
    tuned_val_metrics: dict[str, float | int],
    runtime_sec: float,
    warning_msgs: list[str],
) -> None:
    gap = best_train_auc - best_search_auc
    lines = [
        f"# Tuning Record: {spec.run_id} (`{spec.tune_id}` vs `{spec.baseline_model_id}`)",
        "",
        f"- **Model:** `{spec.display_name}` | **Family:** `{spec.family}`",
        f"- **Owner / Reviewer:** {spec.owner} / {spec.reviewer}",
        f"- **Dataset (`DS001`) SHA-256:** `{EXPECTED_RAW_SHA256}` | **Git Revision:** `{git_rev}`",
        f"- **Config Path & SHA-256:** `{spec.config_path.name}` (`{spec.config_sha256[:16]}...`)",
        f"- **Search Strategy:** `{spec.search_type.upper()}` (`{n_trials}` candidates × `5` train folds, `refit={spec.refit_metric}`)",
        f"- **Runtime (Search + CV OOF + Val Eval):** `{runtime_sec:.2f} s`",
        f"- **Best Parameters:** `{json.dumps(_json_safe(best_params))}`",
        f"- **Search Trial Span (Train CV ROC-AUC):** Best `{best_search_auc:.4f}` | Train-Split Mean `{best_train_auc:.4f}` (Train-CV Gap `{gap:+.4f}`) | Worst Trial `{worst_search_auc:.4f}`",
        f"- **Grid Boundary Hits:** {boundary_hits if boundary_hits else 'None'}",
        f"- **Warnings Captured ({len(warning_msgs)}):** {warning_msgs if warning_msgs else 'None'}",
        "",
        "## Before vs. After Optimization (`SPLIT001` Train 5-Fold CV `N=712` & Validation `N=153`)",
        "",
        "| Metric | Baseline CV (`Mean ± SD`) | Tuned CV (`Mean ± SD`) | Δ CV Mean | Baseline Val (`N=153`) | Tuned Val (`N=153`) |",
        "|---|---:|---:|---:|---:|---:|",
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
        bm, bs = float(base_cv_row[f"{metric_key}_mean"]), float(base_cv_row[f"{metric_key}_sd"])
        tm, ts = tuned_cv_summary[f"{metric_key}_mean"], tuned_cv_summary[f"{metric_key}_sd"]
        bv, tv = float(base_val_row[metric_key]), float(tuned_val_metrics[metric_key])
        lines.append(
            f"| {label} | `{bm:.4f} ± {bs:.4f}` | `{tm:.4f} ± {ts:.4f}` | `{tm - bm:+.4f}` | `{bv:.4f}` | `{tv:.4f}` |"
        )
    lines.extend(
        [
            "",
            f"- **Validation Confusion Matrix (Baseline vs Tuned, `threshold=0.50`):** "
            f"`TP={int(base_val_row['tp'])}, FP={int(base_val_row['fp'])}, FN={int(base_val_row['fn'])}, TN={int(base_val_row['tn'])}` -> "
            f"`TP={tuned_val_metrics['tp']}, FP={tuned_val_metrics['fp']}, FN={tuned_val_metrics['fn']}, TN={tuned_val_metrics['tn']}`",
            "- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`",
        ]
    )
    (out_dir / f"{spec.run_id}_{spec.tune_id}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_all_tuning() -> pd.DataFrame:
    """Execute all preregistered TUNE*.yaml searches strictly inside SPLIT001 train (N=712)."""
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
    assert len(X_train) == int(proto["split"]["expected_counts"]["train"])

    cv = StratifiedKFold(
        n_splits=int(proto["cv"]["n_splits"]),
        shuffle=bool(proto["cv"]["shuffle"]),
        random_state=int(proto["cv"]["random_state"]),
    )
    threshold = float(proto["default_threshold"])
    rare_freq = int(proto["rare_district_min_frequency"])
    git_rev = _git_head_short(root)

    exp_dir = root / "reports" / "experiments"
    tab_dir = root / "reports" / "tables"
    reg_dir = root / "models" / "registry"
    base_cv_df = pd.read_csv(tab_dir / "TAB04_baseline_cv_results.csv").set_index("model_id")
    base_val_df = pd.read_csv(tab_dir / "TAB05_baseline_val_results.csv").set_index("model_id")

    specs = load_tuning_catalog()
    comparison_rows = []
    tuned_oof_df = pd.DataFrame({"row_index": train_idx, "y_train": y_train})
    tuned_val_df = pd.DataFrame({"row_index": val_idx, "y_val": y_val})
    reg_rows = []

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
        captured_warnings: list[str] = []

        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")

            est = instantiate_tuned_estimator(spec)
            pipe = build_full_pipeline(
                est,
                scale_numeric=spec.scale_numeric,
                include_fe=spec.include_fe,
                rare_min_freq=rare_freq,
            )

            common_kwargs = {
                "estimator": pipe,
                "scoring": spec.refit_metric,
                "cv": cv,
                "refit": True,
                "return_train_score": True,
                "error_score": np.nan,
                "n_jobs": -1,
            }
            if spec.search_type == "grid":
                search = GridSearchCV(param_grid=spec.param_space, **common_kwargs)
            elif spec.search_type == "randomized":
                search = RandomizedSearchCV(
                    param_distributions=spec.param_space,
                    n_iter=int(spec.n_iter or 30),
                    random_state=42,
                    **common_kwargs,
                )
            else:
                raise ValueError(f"Unsupported search_type: {spec.search_type}")

            search.fit(X_train, y_train)

            # Archive full cv_results_ table
            cv_trials_df = pd.DataFrame(search.cv_results_).sort_values("rank_test_score")
            cv_trials_df.to_csv(exp_dir / f"{spec.run_id}_{spec.tune_id}_cv_results.csv", index=False, encoding="utf-8")

            best_params = _json_safe(search.best_params_)
            best_idx = int(search.best_index_)
            best_search_auc = float(search.cv_results_["mean_test_score"][best_idx])
            best_train_auc = float(search.cv_results_["mean_train_score"][best_idx])
            worst_search_auc = float(np.nanmin(search.cv_results_["mean_test_score"]))

            # Compute exact OOF scores & fold Mean/SD metrics under identical CV splits
            oof_scores = np.zeros(len(X_train), dtype=float)
            fold_metrics_list = []
            best_template = clone(search.best_estimator_)
            for tr_pos, va_pos in cv.split(X_train, y_train):
                fold_pipe = clone(best_template)
                fold_pipe.fit(X_train.iloc[tr_pos], y_train[tr_pos])
                s_fold = _positive_scores(fold_pipe, X_train.iloc[va_pos])
                oof_scores[va_pos] = s_fold
                fold_metrics_list.append(compute_binary_metrics(y_train[va_pos], s_fold, threshold=threshold))

            # Evaluate refitted train pipeline once on Validation (N=153); test remains locked
            val_scores = _positive_scores(search.best_estimator_, X_val)
            val_metrics = compute_binary_metrics(y_val, val_scores, threshold=threshold)

            for w in wlist:
                msg = f"{w.category.__name__}: {w.message}"
                if msg not in captured_warnings:
                    captured_warnings.append(msg)

        runtime_sec = time.perf_counter() - t0
        tuned_oof_df[spec.tune_id] = oof_scores
        tuned_val_df[spec.tune_id] = val_scores

        tuned_cv_summary = {}
        for k in metric_keys:
            vals = [float(fm[k]) for fm in fold_metrics_list]
            tuned_cv_summary[f"{k}_mean"] = float(np.mean(vals))
            tuned_cv_summary[f"{k}_sd"] = float(np.std(vals))

        base_cv_row = base_cv_df.loc[spec.baseline_model_id]
        base_val_row = base_val_df.loc[spec.baseline_model_id]
        boundary_hits = _boundary_hits(best_params, spec.param_space)

        with (exp_dir / f"{spec.run_id}_{spec.tune_id}_best_params.json").open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "run_id": spec.run_id,
                    "tune_id": spec.tune_id,
                    "baseline_model_id": spec.baseline_model_id,
                    "search_type": spec.search_type,
                    "n_trials": len(cv_trials_df),
                    "best_params": best_params,
                    "search_best_cv_roc_auc": round(best_search_auc, 6),
                    "search_train_split_roc_auc": round(best_train_auc, 6),
                    "boundary_hits": boundary_hits,
                    "warnings_count": len(captured_warnings),
                },
                f,
                indent=2,
            )

        _write_tune_markdown(
            exp_dir,
            spec=spec,
            git_rev=git_rev,
            n_trials=len(cv_trials_df),
            best_params=best_params,
            best_search_auc=best_search_auc,
            best_train_auc=best_train_auc,
            worst_search_auc=worst_search_auc,
            boundary_hits=boundary_hits,
            base_cv_row=base_cv_row,
            tuned_cv_summary=tuned_cv_summary,
            base_val_row=base_val_row,
            tuned_val_metrics=val_metrics,
            runtime_sec=runtime_sec,
            warning_msgs=captured_warnings,
        )

        comparison_rows.append(
            {
                "run_id": spec.run_id,
                "tune_id": spec.tune_id,
                "baseline_model_id": spec.baseline_model_id,
                "display_name": spec.display_name,
                "family": spec.family,
                "search_type": spec.search_type,
                "n_trials": len(cv_trials_df),
                "runtime_sec": round(runtime_sec, 2),
                "warnings_count": len(captured_warnings),
                "base_cv_accuracy_mean": round(float(base_cv_row["accuracy_mean"]), 4),
                "tuned_cv_accuracy_mean": round(tuned_cv_summary["accuracy_mean"], 4),
                "delta_cv_accuracy": round(tuned_cv_summary["accuracy_mean"] - float(base_cv_row["accuracy_mean"]), 4),
                "base_cv_sensitivity_mean": round(float(base_cv_row["pos_recall_sensitivity_mean"]), 4),
                "tuned_cv_sensitivity_mean": round(tuned_cv_summary["pos_recall_sensitivity_mean"], 4),
                "base_cv_specificity_mean": round(float(base_cv_row["specificity_mean"]), 4),
                "tuned_cv_specificity_mean": round(tuned_cv_summary["specificity_mean"], 4),
                "base_cv_pos_f1_mean": round(float(base_cv_row["pos_f1_mean"]), 4),
                "tuned_cv_pos_f1_mean": round(tuned_cv_summary["pos_f1_mean"], 4),
                "base_cv_roc_auc_mean": round(float(base_cv_row["roc_auc_mean"]), 4),
                "tuned_cv_roc_auc_mean": round(tuned_cv_summary["roc_auc_mean"], 4),
                "tuned_cv_roc_auc_sd": round(tuned_cv_summary["roc_auc_sd"], 4),
                "delta_cv_roc_auc": round(tuned_cv_summary["roc_auc_mean"] - float(base_cv_row["roc_auc_mean"]), 4),
                "base_cv_brier_mean": round(float(base_cv_row["brier_score_mean"]), 4),
                "tuned_cv_brier_mean": round(tuned_cv_summary["brier_score_mean"], 4),
                "base_val_roc_auc": round(float(base_val_row["roc_auc"]), 4),
                "tuned_val_roc_auc": round(float(val_metrics["roc_auc"]), 4),
                "tuned_val_accuracy": round(float(val_metrics["accuracy"]), 4),
                "tuned_val_sensitivity": round(float(val_metrics["pos_recall_sensitivity"]), 4),
                "tuned_val_specificity": round(float(val_metrics["specificity"]), 4),
                "tuned_val_pos_f1": round(float(val_metrics["pos_f1"]), 4),
                "tuned_val_brier": round(float(val_metrics["brier_score"]), 4),
                "val_tp": int(val_metrics["tp"]),
                "val_fp": int(val_metrics["fp"]),
                "val_fn": int(val_metrics["fn"]),
                "val_tn": int(val_metrics["tn"]),
                "best_params_json": json.dumps(best_params),
            }
        )

        reg_rows.append(
            {
                "model_id": spec.tune_id,
                "run_id": spec.run_id,
                "display_name": spec.display_name,
                "family": spec.family,
                "core_required": True,
                "owner": spec.owner,
                "scale_numeric": spec.scale_numeric,
                "include_fe": spec.include_fe,
                "config_path": spec.config_path.relative_to(root).as_posix(),
                "config_sha256": spec.config_sha256,
                "cv_roc_auc_mean": round(tuned_cv_summary["roc_auc_mean"], 4),
                "val_roc_auc": round(float(val_metrics["roc_auc"]), 4),
                "status": "Tuned Evaluated (CV+Val)",
            }
        )
        print(
            f"[{spec.run_id}] {spec.display_name:<38s} | "
            f"Base CV AUC={float(base_cv_row['roc_auc_mean']):.4f} -> Tuned={tuned_cv_summary['roc_auc_mean']:.4f} | "
            f"Val AUC={float(val_metrics['roc_auc']):.4f} | Val Brier={float(val_metrics['brier_score']):.4f} | "
            f"{runtime_sec:.2f}s | Warn={len(captured_warnings)}"
        )

    comp_df = pd.DataFrame(comparison_rows).sort_values("tuned_cv_roc_auc_mean", ascending=False).reset_index(drop=True)
    comp_df.to_csv(tab_dir / "TAB06_tuning_before_after.csv", index=False, encoding="utf-8")
    tuned_oof_df.to_csv(exp_dir / "tuned_oof_predictions.csv", index=False, encoding="utf-8")
    tuned_val_df.to_csv(exp_dir / "tuned_val_predictions.csv", index=False, encoding="utf-8")

    # Append/replace tuned entries cleanly in model_registry.csv
    existing_reg = pd.read_csv(reg_dir / "model_registry.csv")
    existing_reg = existing_reg.loc[~existing_reg["model_id"].isin([r["model_id"] for r in reg_rows])]
    updated_reg = pd.concat([existing_reg, pd.DataFrame(reg_rows)], ignore_index=True)
    updated_reg.to_csv(reg_dir / "model_registry.csv", index=False, encoding="utf-8")

    return comp_df


if __name__ == "__main__":
    summary = run_all_tuning()
    print("\n=== TAB06: Before vs After Tuning Summary (Test N=153 LOCKED) ===")
    print(
        summary[
            [
                "tune_id",
                "base_cv_roc_auc_mean",
                "tuned_cv_roc_auc_mean",
                "delta_cv_roc_auc",
                "tuned_val_roc_auc",
                "tuned_val_accuracy",
                "tuned_val_sensitivity",
                "tuned_val_specificity",
                "tuned_val_brier",
            ]
        ].to_string(index=False)
    )
