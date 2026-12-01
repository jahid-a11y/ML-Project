"""Unit tests for DS001 UTF-8-SIG ingestion, SHA-256 check, and schema assertions."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.load_dengue import (
    EXPECTED_COLUMNS,
    EXPECTED_RAW_SHA256,
    EXPECTED_SHAPE,
    RAW_DATA_RELPATH,
    get_project_root,
    load_raw_dengue,
    validate_raw_schema,
    verify_raw_checksum,
)


def test_raw_file_checksum_intact() -> None:
    raw_path = get_project_root() / RAW_DATA_RELPATH
    assert verify_raw_checksum(raw_path) == EXPECTED_RAW_SHA256


def test_load_raw_dengue_strips_bom_and_matches_contract() -> None:
    df = load_raw_dengue()
    assert df.shape == EXPECTED_SHAPE
    assert tuple(df.columns) == EXPECTED_COLUMNS
    assert df.columns[0] == "age"
    assert not df.columns[0].startswith("\ufeff")


def test_validate_raw_schema_rejects_bom_or_missing_column() -> None:
    df = load_raw_dengue()
    corrupted = df.rename(columns={"age": "\ufeffage"})
    with pytest.raises(ValueError, match="Schema mismatch"):
        validate_raw_schema(corrupted)

    dropped = df.drop(columns=["dengue_result"])
    with pytest.raises(ValueError, match="Unexpected dataset shape"):
        validate_raw_schema(dropped)


def test_validate_raw_schema_rejects_unexpected_target_label() -> None:
    df = load_raw_dengue().copy()
    df.loc[0, "dengue_result"] = "Unknown"
    with pytest.raises(ValueError, match="Unexpected target labels"):
        validate_raw_schema(df)


def test_load_raw_dengue_fails_on_hash_mismatch(tmp_path) -> None:
    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_text("age,dengue_result\n20,Positive\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_raw_dengue(bad_csv, verify_hash=True)
