"""Unit and leakage-audit tests for SPLIT001 (70/15/15), cleaners, FE, and Pipelines (STEP-018)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.load_dengue import load_raw_dengue
from src.data.make_split import load_split_indices
from src.preprocessing.cleaners import DengueCleaner
from src.preprocessing.pipelines import build_preprocessing_pipeline
from src.preprocessing.schema import PREDICTOR_COLUMNS, TARGET_COLUMN, encode_target


def test_split001_is_70_15_15_disjoint_and_stratified() -> None:
    df = load_raw_dengue()
    splits = load_split_indices()
    tr, va, te = splits["train"], splits["val"], splits["test"]

    assert len(tr) == 712
    assert len(va) == 153
    assert len(te) == 153
    assert len(tr) + len(va) + len(te) == 1018
    assert set(tr).isdisjoint(va) and set(tr).isdisjoint(te) and set(va).isdisjoint(te)

    y = encode_target(df[TARGET_COLUMN])
    full_rate = y.mean()
    for part_idx in (tr, va, te):
        assert abs(y.iloc[part_idx].mean() - full_rate) < 0.015


def test_cleaner_handles_temperature_defects_and_district_normalization() -> None:
    df = load_raw_dengue()
    X = df.loc[:, list(PREDICTOR_COLUMNS)].copy()
    cleaned = DengueCleaner().fit_transform(X)

    # Row 264 ('8') and row 467 ('Munshiganj') + 12 nulls => 14 NaNs and flag == 1.0
    assert int(cleaned["temp_missing_flag"].sum()) == 14
    assert np.isnan(cleaned.loc[264, "max_temperature_f"])
    assert np.isnan(cleaned.loc[467, "max_temperature_f"])
    assert cleaned["district"].nunique() == 18
    assert cleaned.loc[cleaned["district"] == "Munshiganj"].shape[0] == 20


def test_pipeline_fit_is_strictly_fold_local_without_leakage() -> None:
    df = load_raw_dengue()
    splits = load_split_indices()
    X_train = df.iloc[splits["train"]].loc[:, list(PREDICTOR_COLUMNS)].copy()
    X_val = df.iloc[splits["val"]].loc[:, list(PREDICTOR_COLUMNS)].copy()

    # Inject extreme values in X_val to prove fit() on X_train is unaffected
    X_val_extreme = X_val.copy()
    X_val_extreme["age"] = 999
    X_val_extreme["max_temperature_f"] = "108"
    X_val_extreme.iloc[0, X_val_extreme.columns.get_loc("district")] = "Sylhet_Unseen_Test"

    pipe = build_preprocessing_pipeline(scale_numeric=True, include_fe=True, rare_min_freq=5)
    pipe.fit(X_train)

    expected_train_temp_median = float(
        DengueCleaner().fit_transform(X_train)["max_temperature_f"].median()
    )
    fitted_temp_idx = list(pipe.named_steps["imputer"].columns).index("max_temperature_f")
    assert pipe.named_steps["imputer"].imputer_.statistics_[fitted_temp_idx] == expected_train_temp_median

    x_tr_out = pipe.transform(X_train)
    x_va_out = pipe.transform(X_val_extreme)
    feature_names = pipe.named_steps["encoder"].get_feature_names_out()

    assert not np.isnan(x_tr_out).any()
    assert not np.isnan(x_va_out).any()
    assert x_tr_out.shape[1] == len(feature_names)
    assert x_va_out.shape[1] == len(feature_names)
