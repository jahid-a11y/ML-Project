"""Tests verifying tuning config preregistration (>=3 models, distinct families, valid param prefixes)."""

from __future__ import annotations

from src.models.run_tuning import instantiate_tuned_estimator, load_tuning_catalog
from src.preprocessing.pipelines import build_full_pipeline


def test_tuning_catalog_preregisters_at_least_three_distinct_families() -> None:
    specs = load_tuning_catalog()
    families = {s.family for s in specs}

    assert len(specs) >= 3
    assert len(families) >= 3


def test_tuning_param_keys_match_pipeline_parameters() -> None:
    for spec in load_tuning_catalog():
        est = instantiate_tuned_estimator(spec)
        pipe = build_full_pipeline(
            est,
            scale_numeric=spec.scale_numeric,
            include_fe=spec.include_fe,
            rare_min_freq=5,
        )
        valid_keys = set(pipe.get_params().keys())
        for param_key in spec.param_space:
            assert param_key in valid_keys, f"Invalid pipeline param '{param_key}' in {spec.tune_id}"
