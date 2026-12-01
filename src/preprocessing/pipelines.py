"""Leakage-safe mixed-type ColumnTransformer and full Scikit-learn Pipeline factory (STEP-017)."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing.cleaners import DengueCleaner
from src.preprocessing.features import (
    ENGINEERED_BINARY_COLS,
    ENGINEERED_NUMERIC_COLS,
    DengueFeatureEngineer,
    NumericMedianImputer,
)
from src.preprocessing.schema import (
    ALL_BASE_NUMERIC_COLS,
    ALL_BINARY_COLS,
    GEOGRAPHIC_COLS,
    MULTICLASS_3LEVEL_COLS,
)


def build_column_transformer(
    *,
    scale_numeric: bool = True,
    include_fe: bool = False,
    rare_min_freq: int = 5,
    include_district: bool = True,
) -> ColumnTransformer:
    """Build fold-local encoder/scaler transformer over cleaned (and optionally engineered) fields."""
    num_cols = list(ALL_BASE_NUMERIC_COLS)
    bin_cols = list(ALL_BINARY_COLS) + ["temp_missing_flag"]
    if include_fe:
        num_cols = num_cols + list(ENGINEERED_NUMERIC_COLS)
        bin_cols = bin_cols + list(ENGINEERED_BINARY_COLS)

    num_transformer = StandardScaler() if scale_numeric else "passthrough"

    transformers = [
        ("num", num_transformer, num_cols),
        ("bin", "passthrough", bin_cols),
        (
            "cat3",
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            list(MULTICLASS_3LEVEL_COLS),
        ),
    ]

    if include_district:
        transformers.append(
            (
                "geo",
                OneHotEncoder(
                    min_frequency=rare_min_freq,
                    handle_unknown="infrequent_if_exist",
                    sparse_output=False,
                ),
                list(GEOGRAPHIC_COLS),
            )
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_preprocessing_pipeline(
    *,
    scale_numeric: bool = True,
    include_fe: bool = False,
    rare_min_freq: int = 5,
    include_district: bool = True,
) -> Pipeline:
    """Return preprocessing-only Pipeline fit safely within each training fold."""
    return Pipeline(
        steps=[
            ("cleaner", DengueCleaner()),
            ("imputer", NumericMedianImputer()),
            ("engineer", DengueFeatureEngineer(include_fe=include_fe)),
            (
                "encoder",
                build_column_transformer(
                    scale_numeric=scale_numeric,
                    include_fe=include_fe,
                    rare_min_freq=rare_min_freq,
                    include_district=include_district,
                ),
            ),
        ]
    )


def build_full_pipeline(
    estimator,
    *,
    scale_numeric: bool = True,
    include_fe: bool = False,
    rare_min_freq: int = 5,
    include_district: bool = True,
) -> Pipeline:
    """Attach an estimator directly to the fold-safe preprocessing steps."""
    prep = build_preprocessing_pipeline(
        scale_numeric=scale_numeric,
        include_fe=include_fe,
        rare_min_freq=rare_min_freq,
        include_district=include_district,
    )
    return Pipeline(steps=prep.steps + [("clf", estimator)])
