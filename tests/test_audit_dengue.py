"""Unit tests for DS001 schema summary and data-quality audit calculations."""

from __future__ import annotations

from src.data.audit_dengue import build_quality_audit, build_schema_summary, canonicalize_district
from src.data.load_dengue import load_raw_dengue


def test_schema_summary_covers_all_23_columns() -> None:
    df = load_raw_dengue()
    schema_df = build_schema_summary(df)
    assert len(schema_df) == 23
    assert schema_df["null_count"].sum() == 12


def test_quality_audit_detects_exact_known_defects() -> None:
    df = load_raw_dengue()
    audit_df, meta = build_quality_audit(df)
    counts = dict(zip(audit_df["check_id"], audit_df["affected_count"]))

    assert counts["QA-01"] == 12
    assert counts["QA-02"] == 1
    assert counts["QA-03"] == 1
    assert counts["QA-04"] == 296
    assert counts["QA-07"] == 2
    assert counts["QA-09"] == 23
    assert counts["QA-10"] == 0
    assert meta["dist_canon_nunique"] == 18


def test_canonicalize_district_normalizes_spaces_case_and_typos() -> None:
    df = load_raw_dengue()
    canon = canonicalize_district(df["district"])
    assert canon.nunique() == 18
    assert int((canon == "Dhaka").sum()) == 724
    assert int((canon == "Munshiganj").sum()) == 20
