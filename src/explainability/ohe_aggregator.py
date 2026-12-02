"""Aggregate OHE-split SHAP / attribution matrices back to original predictors (STEP-033)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from src.preprocessing.schema import GEOGRAPHIC_COLS, MULTICLASS_3LEVEL_COLS, PREDICTOR_COLUMNS


def map_transformed_feature_to_original(
    transformed_name: str,
    *,
    merge_temp_flag: bool = False,
) -> str:
    """Map ColumnTransformer output name back to its parent predictor cleanly."""
    if "__" not in transformed_name:
        return transformed_name
    prefix, rest = transformed_name.split("__", 1)

    if prefix == "num":
        return rest
    if prefix == "bin":
        if merge_temp_flag and rest == "temp_missing_flag":
            return "max_temperature_f"
        return rest
    if prefix == "cat3":
        for orig_col in MULTICLASS_3LEVEL_COLS:
            if rest == orig_col or rest.startswith(f"{orig_col}_"):
                return orig_col
    if prefix == "geo":
        for orig_col in GEOGRAPHIC_COLS:
            if rest == orig_col or rest.startswith(f"{orig_col}_"):
                return orig_col

    raise ValueError(f"Unrecognized transformed feature name: '{transformed_name}'")


def aggregate_shap_values(
    shap_matrix: np.ndarray,
    transformed_feature_names: Sequence[str],
    *,
    merge_temp_flag: bool = False,
) -> tuple[np.ndarray, list[str]]:
    """Sum transformed-feature SHAP attributions back to original predictors via additivity."""
    arr = np.asarray(shap_matrix, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[1] != len(transformed_feature_names):
        raise ValueError(
            f"Shape mismatch: shap_matrix has {arr.shape[1]} cols vs {len(transformed_feature_names)} names."
        )

    parent_order: list[str] = list(PREDICTOR_COLUMNS)
    if not merge_temp_flag:
        parent_order.append("temp_missing_flag")

    groups: dict[str, list[int]] = {name: [] for name in parent_order}
    for col_idx, tname in enumerate(transformed_feature_names):
        parent = map_transformed_feature_to_original(str(tname), merge_temp_flag=merge_temp_flag)
        if parent not in groups:
            groups[parent] = []
            parent_order.append(parent)
        groups[parent].append(col_idx)

    grouped_cols = [name for name in parent_order if groups[name]]
    out = np.zeros((arr.shape[0], len(grouped_cols)), dtype=float)
    for out_idx, parent in enumerate(grouped_cols):
        out[:, out_idx] = arr[:, groups[parent]].sum(axis=1)

    return out, grouped_cols


def verify_shap_additivity(
    raw_shap: np.ndarray,
    grouped_shap: np.ndarray,
    *,
    base_value: float | np.ndarray | None = None,
    predictions: np.ndarray | None = None,
    tol: float = 1e-6,
) -> float:
    """Verify exact sum preservation between raw OHE SHAP and grouped predictor SHAP."""
    raw_sum = np.asarray(raw_shap, dtype=float).sum(axis=1)
    grp_sum = np.asarray(grouped_shap, dtype=float).sum(axis=1)
    grouping_diff = float(np.max(np.abs(raw_sum - grp_sum)))
    if grouping_diff > tol:
        raise AssertionError(f"Grouped SHAP additivity check failed: max diff {grouping_diff} > {tol}")

    if base_value is not None and predictions is not None:
        pred_arr = np.asarray(predictions, dtype=float)
        reconstructed = np.asarray(base_value, dtype=float) + grp_sum
        pred_diff = float(np.max(np.abs(pred_arr - reconstructed)))
        if pred_diff > tol:
            raise AssertionError(f"SHAP prediction reconstruction diff {pred_diff} > {tol}")
        return max(grouping_diff, pred_diff)
    return grouping_diff


def grouped_mean_abs_importance(
    grouped_shap: np.ndarray,
    grouped_names: Sequence[str],
) -> pd.DataFrame:
    """Summarize global mean |SHAP| and signed correlation tendency per parent feature."""
    arr = np.asarray(grouped_shap, dtype=float)
    mean_abs = np.mean(np.abs(arr), axis=0)
    mean_signed = np.mean(arr, axis=0)
    return (
        pd.DataFrame(
            {
                "feature": list(grouped_names),
                "mean_abs_shap": mean_abs,
                "mean_signed_shap": mean_signed,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
