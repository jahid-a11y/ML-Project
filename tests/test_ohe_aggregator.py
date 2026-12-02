"""Unit tests for OHE feature-name mapping and Shapley additivity preservation (STEP-033)."""

from __future__ import annotations

import numpy as np

from src.explainability.ohe_aggregator import (
    aggregate_shap_values,
    map_transformed_feature_to_original,
    verify_shap_additivity,
)
from src.models.catalog import instantiate_estimator, load_model_catalog
from src.preprocessing.pipelines import build_preprocessing_pipeline
from src.data.load_dengue import load_raw_dengue
from src.data.make_split import load_split_indices
from src.preprocessing.schema import PREDICTOR_COLUMNS


def test_transformed_feature_mapping_covers_real_pipeline_columns() -> None:
    df = load_raw_dengue()
    train_idx = load_split_indices()["train"]
    X_tr = df.iloc[train_idx].loc[:, list(PREDICTOR_COLUMNS)]

    prep = build_preprocessing_pipeline(scale_numeric=False, include_fe=False, rare_min_freq=5)
    prep.fit(X_tr)
    tnames = prep.named_steps["encoder"].get_feature_names_out()

    parents_22 = {map_transformed_feature_to_original(n, merge_temp_flag=True) for n in tnames}
    assert parents_22 == set(PREDICTOR_COLUMNS)


def test_grouped_shap_preserves_exact_row_additivity() -> None:
    rng = np.random.default_rng(42)
    tnames = [
        "num__age",
        "num__fever_days",
        "num__max_temperature_f",
        "bin__temp_missing_flag",
        "cat3__area_type_Rural",
        "cat3__area_type_Semi-urban",
        "cat3__area_type_Urban",
        "cat3__household_dengue_exposure_14d_No",
        "cat3__household_dengue_exposure_14d_Not sure",
        "cat3__household_dengue_exposure_14d_Yes",
        "geo__district_Dhaka",
        "geo__district_infrequent_sklearn",
    ]
    raw_shap = rng.normal(0.0, 0.25, size=(20, len(tnames)))
    base_val = 0.62
    preds = base_val + raw_shap.sum(axis=1)

    grouped, names = aggregate_shap_values(raw_shap, tnames, merge_temp_flag=True)
    max_diff = verify_shap_additivity(raw_shap, grouped, base_value=base_val, predictions=preds, tol=1e-12)

    assert "area_type" in names and "household_dengue_exposure_14d" in names and "district" in names
    assert "temp_missing_flag" not in names
    assert max_diff <= 1e-12
