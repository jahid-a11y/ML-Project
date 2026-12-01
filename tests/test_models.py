"""Tests verifying model catalog course coverage (>=8 models, >=5 families, ensemble, NN) and estimator instantiation."""

from __future__ import annotations

from src.models.catalog import instantiate_estimator, load_model_catalog


def test_catalog_meets_course_model_and_family_requirements() -> None:
    specs = load_model_catalog()
    core_specs = [s for s in specs if s.core_required]
    families = {s.family for s in specs}

    assert len(core_specs) >= 8
    assert len(specs) >= 8
    assert len(families) >= 5
    assert any("Ensemble" in fam for fam in families)
    assert any("Neural" in fam for fam in families)


def test_all_catalog_estimators_instantiate_cleanly() -> None:
    for spec in load_model_catalog():
        est = instantiate_estimator(spec)
        assert est is not None
