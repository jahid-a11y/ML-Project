"""Strict bilingual input validation for single-patient & batch CSV screening (STEP-039, A01-A14)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.preprocessing.schema import (
    AREA_TYPE_CANONICAL,
    BINARY_YES_NO_COLS,
    DISTRICT_TYPO_MAP,
    EXPOSURE_3LEVEL_CANONICAL,
    GENDER_COLUMN,
    GENDER_MAP,
    PREDICTOR_COLUMNS,
    TEMP_MAX_F,
    TEMP_MIN_F,
    YES_NO_MAP,
    strip_bilingual_suffix,
)

# Biological & survey UI bounds (STEP-039)
NUMERIC_BOUNDS: dict[str, tuple[float, float, str]] = {
    "age": (1.0, 120.0, "Age / বয়স"),
    "fever_days": (0.0, 30.0, "Fever duration (days) / জ্বরের দিন"),
    "max_temperature_f": (TEMP_MIN_F, TEMP_MAX_F, "Max temperature (°F) / সর্বোচ্চ তাপমাত্রা"),
    "headache_severity": (0.0, 10.0, "Headache severity (0–10) / মাথাব্যথা"),
    "retro_orbital_pain": (0.0, 10.0, "Retro-orbital pain (0–10) / চোখের পেছনে ব্যথা"),
    "muscle_pain": (0.0, 10.0, "Muscle pain (0–10) / পেশি ব্যথা"),
    "joint_pain": (0.0, 10.0, "Joint pain (0–10) / জয়েন্ট ব্যথা"),
    "vomiting_per_day": (0.0, 30.0, "Vomiting per day / দিনে বমি"),
}

VALID_GENDER_DISPLAY = ("Male (পুরুষ)", "Female (মহিলা)")
VALID_YES_NO_DISPLAY = ("Yes (হ্যাঁ)", "No (না)")
VALID_AREA_DISPLAY = (
    "City Corporation / Urban Area (সিটি কর্পোরেশন / শহর অঞ্চল)",
    "Municipality / Semi-urban Area (পৌরসভা / আধা-শহর অঞ্চল)",
    "Village / Rural Area (গ্রাম / পল্লি অঞ্চল)",
)
VALID_EXPOSURE_DISPLAY = ("Yes (হ্যাঁ)", "No (না)", "Not sure (নিশ্চিত নই)")

_BN_GENDER_ALIASES: dict[str, str] = {
    "পুরুষ": "Male (পুরুষ)",
    "মহিলা": "Female (মহিলা)",
}
_BN_YES_NO_ALIASES: dict[str, str] = {
    "হ্যাঁ": "Yes (হ্যাঁ)",
    "না": "No (না)",
}
_BN_AREA_ALIASES: dict[str, str] = {
    "সিটি কর্পোরেশন / শহর অঞ্চল": "City Corporation / Urban Area (সিটি কর্পোরেশন / শহর অঞ্চল)",
    "পৌরসভা / আধা-শহর অঞ্চল": "Municipality / Semi-urban Area (পৌরসভা / আধা-শহর অঞ্চল)",
    "গ্রাম / পল্লি অঞ্চল": "Village / Rural Area (গ্রাম / পল্লি অঞ্চল)",
}
_BN_EXPOSURE_ALIASES: dict[str, str] = {
    "হ্যাঁ": "Yes (হ্যাঁ)",
    "না": "No (না)",
    "নিশ্চিত নই": "Not sure (নিশ্চিত নই)",
}

CANONICAL_DISTRICTS: tuple[str, ...] = (
    "Dhaka",
    "Gazipur",
    "Narayanganj",
    "Chattogram",
    "Cumilla",
    "Sylhet",
    "Rajshahi",
    "Khulna",
    "Barishal",
    "Rangpur",
    "Mymensingh",
    "Munshiganj",
    "Tangail",
    "Narsingdi",
    "Manikganj",
    "Faridpur",
    "Madaripur",
    "Shariatpur",
    "Chandpur",
    "Brahmanbaria",
    "Kishoreganj",
    "Naogaon",
    "Sirajganj",
    "Noakhali",
)


class InputValidationError(ValueError):
    """Actionable bilingual validation error raised before model invocation."""


def _parse_finite_float(raw: Any, field_name: str, label: str) -> float:
    if raw is None or (isinstance(raw, float) and not math.isfinite(raw)):
        raise InputValidationError(
            f"Invalid numeric input for `{field_name}` ({label}): missing or non-finite (`NaN`/`Inf`)."
        )
    if isinstance(raw, bool):
        raise InputValidationError(f"Invalid boolean input for `{field_name}` ({label}).")
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            raise InputValidationError(f"Empty input for `{field_name}` ({label}).")
        try:
            val = float(stripped)
        except ValueError as exc:
            raise InputValidationError(
                f"Non-numeric entry '{stripped}' in `{field_name}` ({label}) — expected a finite number."
            ) from exc
    else:
        try:
            val = float(raw)
        except (TypeError, ValueError) as exc:
            raise InputValidationError(f"Invalid value '{raw}' in `{field_name}` ({label}).") from exc

    if not math.isfinite(val):
        raise InputValidationError(f"Non-finite number (`NaN`/`Inf`) rejected in `{field_name}` ({label}).")
    return val


def _canonicalize_district(raw: Any) -> str:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        raise InputValidationError("`district` (জেলা) cannot be blank or NaN.")
    cleaned = str(raw).strip()
    if not cleaned or cleaned.lower() in {"nan", "none", "null"}:
        raise InputValidationError("`district` (জেলা) cannot be empty.")
    titled = cleaned.title()
    return DISTRICT_TYPO_MAP.get(titled, titled)


def _validate_categorical_token(
    raw: Any,
    col: str,
    allowed_map: dict[str, Any],
    bn_aliases: dict[str, str] | None = None,
) -> str:
    if raw is None or (isinstance(raw, float) and pd.isna(raw)):
        raise InputValidationError(f"Missing categorical value in `{col}`.")
    s = str(raw).strip()
    if s in allowed_map or strip_bilingual_suffix(s) in allowed_map:
        return s
    if bn_aliases and s in bn_aliases:
        return bn_aliases[s]
    raise InputValidationError(
        f"Unrecognized value '{s}' for `{col}`. Expected valid English/Bengali survey category."
    )


def validate_single_record(
    record: dict[str, Any],
    *,
    temp_not_measured: bool = False,
) -> pd.DataFrame:
    """Validate and canonicalize one 22-predictor screening input into a clean 1-row DataFrame."""
    missing = [c for c in PREDICTOR_COLUMNS if c not in record]
    if missing:
        raise InputValidationError(f"Missing required field(s): {', '.join(missing)}")

    extra = [k for k in record.keys() if k not in PREDICTOR_COLUMNS]
    if extra:
        raise InputValidationError(f"Unexpected extra field(s) rejected: {', '.join(extra)}")

    clean_row: dict[str, Any] = {}

    # Numeric fields with biological bounds
    for col, (lo, hi, label) in NUMERIC_BOUNDS.items():
        if col == "max_temperature_f" and temp_not_measured:
            clean_row[col] = np.nan
            continue
        val = _parse_finite_float(record[col], col, label)
        if val < lo or val > hi:
            extra_hint = " (or check 'Not Measured / Unknown')" if col == "max_temperature_f" else ""
            raise InputValidationError(
                f"`{col}` ({label}) = {val:g} is outside plausible range [{lo:g}, {hi:g}]{extra_hint}."
            )
        clean_row[col] = val

    # District canonicalization (A08 whitespace/typo + A09 unseen safe)
    clean_row["district"] = _canonicalize_district(record["district"])

    # Categorical bilingual tokens (EN short, EN+BN survey strings, or standalone BN)
    clean_row[GENDER_COLUMN] = _validate_categorical_token(
        record[GENDER_COLUMN], GENDER_COLUMN, GENDER_MAP, _BN_GENDER_ALIASES
    )
    for col in BINARY_YES_NO_COLS:
        clean_row[col] = _validate_categorical_token(record[col], col, YES_NO_MAP, _BN_YES_NO_ALIASES)
    clean_row["area_type"] = _validate_categorical_token(
        record["area_type"], "area_type", AREA_TYPE_CANONICAL, _BN_AREA_ALIASES
    )
    for col in ("household_dengue_exposure_14d", "stagnant_water"):
        clean_row[col] = _validate_categorical_token(
            record[col], col, EXPOSURE_3LEVEL_CANONICAL, _BN_EXPOSURE_ALIASES
        )

    return pd.DataFrame([[clean_row[c] for c in PREDICTOR_COLUMNS]], columns=list(PREDICTOR_COLUMNS))


def validate_batch_dataframe(
    raw_df: pd.DataFrame,
    *,
    allow_missing_temp: bool = False,
) -> pd.DataFrame:
    """Validate an uploaded in-memory batch DataFrame strictly against PREDICTOR_COLUMNS (A02-A09)."""
    if raw_df is None or len(raw_df) == 0:
        raise InputValidationError("Uploaded CSV contains zero data rows.")

    incoming_cols = list(raw_df.columns)
    missing = [c for c in PREDICTOR_COLUMNS if c not in incoming_cols]
    if missing:
        raise InputValidationError(f"Missing required column(s): {', '.join(missing)}")

    extra = [c for c in incoming_cols if c not in PREDICTOR_COLUMNS]
    if extra:
        raise InputValidationError(f"Unexpected extra column(s) rejected: {', '.join(extra)}")

    # A04: Explicit alignment by column name regardless of CSV column order
    reordered = raw_df.loc[:, list(PREDICTOR_COLUMNS)]

    validated_rows: list[pd.DataFrame] = []
    for row_num, (_, series) in enumerate(reordered.iterrows(), start=1):
        rec = series.to_dict()
        raw_t = rec.get("max_temperature_f")
        t_is_na = raw_t is None or (isinstance(raw_t, float) and pd.isna(raw_t)) or (isinstance(raw_t, str) and not raw_t.strip())
        if allow_missing_temp and t_is_na:
            row_valid = validate_single_record(rec, temp_not_measured=True)
        else:
            try:
                row_valid = validate_single_record(rec, temp_not_measured=False)
            except InputValidationError as exc:
                raise InputValidationError(f"Row {row_num}: {exc}") from exc
        validated_rows.append(row_valid)

    return pd.concat(validated_rows, ignore_index=True)
