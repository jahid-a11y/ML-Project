"""Fold-local numeric imputation wrapper and domain feature engineering (STEP-016)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer

from src.preprocessing.schema import ALL_BASE_NUMERIC_COLS, BINARY_YES_NO_COLS

ENGINEERED_NUMERIC_COLS: tuple[str, ...] = (
    "pain_severity_mean",
    "early_symptom_count",
    "exposure_risk_score",
)
ENGINEERED_BINARY_COLS: tuple[str, ...] = (
    "warning_sign_flag",
    "high_fever_flag",
)
ALL_ENGINEERED_COLS: tuple[str, ...] = ENGINEERED_NUMERIC_COLS + ENGINEERED_BINARY_COLS

EARLY_SYMPTOM_COLS: tuple[str, ...] = tuple(c for c in BINARY_YES_NO_COLS if c.startswith("early_"))


class NumericMedianImputer(BaseEstimator, TransformerMixin):
    """Fit SimpleImputer(median) strictly on training fold numeric columns, preserving DataFrame."""

    def __init__(self, columns: tuple[str, ...] = ALL_BASE_NUMERIC_COLS):
        self.columns = columns

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803
        self.imputer_ = SimpleImputer(strategy="median")
        self.imputer_.fit(X.loc[:, list(self.columns)])
        self.feature_names_in_ = np.asarray(X.columns.tolist(), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        out = X.copy()
        imputed = self.imputer_.transform(out.loc[:, list(self.columns)])
        for idx, col in enumerate(self.columns):
            out[col] = imputed[:, idx]
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if hasattr(self, "feature_names_in_"):
            return self.feature_names_in_
        return np.asarray(list(input_features or []), dtype=object)


class DengueFeatureEngineer(BaseEstimator, TransformerMixin):
    """Row-wise domain clinical & exposure feature generator (zero cross-row leakage)."""

    def __init__(self, include_fe: bool = True):
        self.include_fe = include_fe

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803
        self.feature_names_in_ = np.asarray(X.columns.tolist(), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        out = X.copy()
        if not self.include_fe:
            return out

        pain_cols = ["headache_severity", "retro_orbital_pain", "muscle_pain", "joint_pain"]
        out["pain_severity_mean"] = out.loc[:, pain_cols].mean(axis=1).astype(float)
        out["early_symptom_count"] = out.loc[:, list(EARLY_SYMPTOM_COLS)].sum(axis=1).astype(float)
        out["warning_sign_flag"] = (
            (out["early_bleeding"] == 1.0)
            | (out["early_abdominal_pain"] == 1.0)
            | (out["vomiting_per_day"] >= 3.0)
        ).astype(float)
        out["high_fever_flag"] = (out["max_temperature_f"] >= 103.0).astype(float)
        out["exposure_risk_score"] = (
            (out["household_dengue_exposure_14d"] == "Yes").astype(float)
            + (out["stagnant_water"] == "Yes").astype(float)
        ).astype(float)
        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        base = list(self.feature_names_in_) if hasattr(self, "feature_names_in_") else list(input_features or [])
        if not self.include_fe:
            return np.asarray(base, dtype=object)
        return np.asarray(base + list(ALL_ENGINEERED_COLS), dtype=object)
