"""Stateless deterministic cleaning transformer (DEC001-DEC004) for Dengue survey records."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.preprocessing.schema import (
    ALL_BASE_NUMERIC_COLS,
    AREA_TYPE_CANONICAL,
    BINARY_YES_NO_COLS,
    DISTRICT_TYPO_MAP,
    EXPOSURE_3LEVEL_CANONICAL,
    GENDER_COLUMN,
    GENDER_MAP,
    NUMERIC_CLEAN_COLS,
    PREDICTOR_COLUMNS,
    TEMP_MAX_F,
    TEMP_MIN_F,
    YES_NO_MAP,
    strip_bilingual_suffix,
)


def _map_strict(series: pd.Series, mapping: dict[str, int | str], col_name: str) -> pd.Series:
    stripped = series.astype(str).str.strip()
    mapped = stripped.map(mapping)
    if mapped.isna().any():
        # Fallback: strip parenthetical suffix before lookup
        fallback = stripped.map(strip_bilingual_suffix).map(mapping)
        mapped = mapped.fillna(fallback)
    if mapped.isna().any():
        bad = sorted(stripped[mapped.isna()].unique().tolist())
        raise ValueError(f"Unexpected values in column '{col_name}': {bad}")
    return mapped


class DengueCleaner(BaseEstimator, TransformerMixin):
    """Apply stateless cleaning and bilingual canonicalization without learning dataset stats."""

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803
        self.feature_names_in_ = np.asarray(list(PREDICTOR_COLUMNS), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=list(PREDICTOR_COLUMNS))
        missing_cols = [c for c in PREDICTOR_COLUMNS if c not in X.columns]
        if missing_cols:
            raise ValueError(f"Missing required predictor columns: {missing_cols}")

        out = X.loc[:, list(PREDICTOR_COLUMNS)].copy()

        # Numeric columns: enforce numeric dtypes cleanly
        for col in NUMERIC_CLEAN_COLS:
            out[col] = pd.to_numeric(out[col], errors="raise").astype(float)

        # DEC001: Coerce non-numeric ('Munshiganj') & out-of-range ('8' F) to NaN + indicator
        temp_num = pd.to_numeric(out["max_temperature_f"], errors="coerce")
        temp_valid = temp_num.where((temp_num >= TEMP_MIN_F) & (temp_num <= TEMP_MAX_F), np.nan)
        out["temp_missing_flag"] = temp_valid.isna().astype(float)
        out["max_temperature_f"] = temp_valid.astype(float)

        # DEC002: Deterministic district normalization (whitespace, casing, canonical spellings)
        out["district"] = (
            out["district"].astype(str).str.strip().str.title().replace(DISTRICT_TYPO_MAP)
        )

        # Binary bilingual columns -> float (0.0 / 1.0)
        out[GENDER_COLUMN] = _map_strict(out[GENDER_COLUMN], GENDER_MAP, GENDER_COLUMN).astype(float)
        for col in BINARY_YES_NO_COLS:
            out[col] = _map_strict(out[col], YES_NO_MAP, col).astype(float)

        # DEC004: Canonicalize 3-level categoricals preserving 'Not sure'
        out["area_type"] = _map_strict(out["area_type"], AREA_TYPE_CANONICAL, "area_type").astype(str)
        for col in ("household_dengue_exposure_14d", "stagnant_water"):
            out[col] = _map_strict(out[col], EXPOSURE_3LEVEL_CANONICAL, col).astype(str)

        return out

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        cols = list(PREDICTOR_COLUMNS) + ["temp_missing_flag"]
        return np.asarray(cols, dtype=object)


def get_cleaned_numeric_columns() -> tuple[str, ...]:
    """Return numeric column names emitted by DengueCleaner."""
    return ALL_BASE_NUMERIC_COLS
