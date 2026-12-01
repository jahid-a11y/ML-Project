"""Single source of truth for feature contract, target encoding, and bilingual normalization."""

from __future__ import annotations

import re
import pandas as pd

TARGET_COLUMN = "dengue_result"
POSITIVE_LABEL = "Dengue Positive (ডেঙ্গু পজিটিভ)"
NEGATIVE_LABEL = "Dengue Negative (ডেঙ্গু নেগেটিভ)"

TARGET_TO_INT: dict[str, int] = {
    POSITIVE_LABEL: 1,
    "Dengue Positive": 1,
    NEGATIVE_LABEL: 0,
    "Dengue Negative": 0,
}

INT_TO_TARGET: dict[int, str] = {
    1: "Dengue Positive",
    0: "Dengue Negative",
}

NUMERIC_CLEAN_COLS: tuple[str, ...] = (
    "age",
    "fever_days",
    "headache_severity",
    "retro_orbital_pain",
    "muscle_pain",
    "joint_pain",
    "vomiting_per_day",
)

DIRTY_NUMERIC_COLS: tuple[str, ...] = ("max_temperature_f",)

ALL_BASE_NUMERIC_COLS: tuple[str, ...] = NUMERIC_CLEAN_COLS + DIRTY_NUMERIC_COLS

GENDER_COLUMN = "gender"
BINARY_YES_NO_COLS: tuple[str, ...] = (
    "ever_dengue",
    "early_nausea",
    "early_rash",
    "early_bleeding",
    "early_abdominal_pain",
    "early_fatigue",
    "early_appetite_loss",
    "early_chills",
    "early_diarrhea",
)
ALL_BINARY_COLS: tuple[str, ...] = (GENDER_COLUMN,) + BINARY_YES_NO_COLS

MULTICLASS_3LEVEL_COLS: tuple[str, ...] = (
    "area_type",
    "household_dengue_exposure_14d",
    "stagnant_water",
)

GEOGRAPHIC_COLS: tuple[str, ...] = ("district",)

PREDICTOR_COLUMNS: tuple[str, ...] = (
    "age",
    "gender",
    "district",
    "area_type",
    "ever_dengue",
    "household_dengue_exposure_14d",
    "stagnant_water",
    "fever_days",
    "max_temperature_f",
    "headache_severity",
    "retro_orbital_pain",
    "muscle_pain",
    "joint_pain",
    "vomiting_per_day",
    "early_nausea",
    "early_rash",
    "early_bleeding",
    "early_abdominal_pain",
    "early_fatigue",
    "early_appetite_loss",
    "early_chills",
    "early_diarrhea",
)

GENDER_MAP: dict[str, int] = {
    "Male (পুরুষ)": 1,
    "Male": 1,
    "Female (মহিলা)": 0,
    "Female": 0,
}

YES_NO_MAP: dict[str, int] = {
    "Yes (হ্যাঁ)": 1,
    "Yes": 1,
    "No (না)": 0,
    "No": 0,
}

AREA_TYPE_CANONICAL: dict[str, str] = {
    "City Corporation / Urban Area (সিটি কর্পোরেশন / শহর অঞ্চল)": "Urban",
    "City Corporation / Urban Area": "Urban",
    "Urban": "Urban",
    "Municipality / Semi-urban Area (পৌরসভা / আধা-শহর অঞ্চল)": "Semi-urban",
    "Municipality / Semi-urban Area": "Semi-urban",
    "Semi-urban": "Semi-urban",
    "Village / Rural Area (গ্রাম / পল্লি অঞ্চল)": "Rural",
    "Village / Rural Area": "Rural",
    "Rural": "Rural",
}

EXPOSURE_3LEVEL_CANONICAL: dict[str, str] = {
    "Yes (হ্যাঁ)": "Yes",
    "Yes": "Yes",
    "No (না)": "No",
    "No": "No",
    "Not sure (নিশ্চিত নই)": "Not sure",
    "Not sure": "Not sure",
}

DISTRICT_TYPO_MAP: dict[str, str] = {
    "Munsiganj": "Munshiganj",
    "Chadpur": "Chandpur",
    "Kishorganj": "Kishoreganj",
}

# Biological plausibility bounds for max_temperature_f in Fahrenheit (DEC001)
TEMP_MIN_F = 95.0
TEMP_MAX_F = 108.0

_PAREN_RE = re.compile(r"\s*\([^)]*\)")


def strip_bilingual_suffix(value: str) -> str:
    """Strip parenthetical Bengali annotation and extra whitespace cleanly."""
    return _PAREN_RE.sub("", str(value)).strip()


def encode_target(series: pd.Series) -> pd.Series:
    """Encode target labels to binary int Series (1=Dengue Positive, 0=Dengue Negative)."""
    cleaned = series.astype(str).str.strip()
    mapped = cleaned.map(TARGET_TO_INT)
    if mapped.isna().any():
        bad = sorted(cleaned[mapped.isna()].unique().tolist())
        raise ValueError(f"Unrecognized target labels encountered: {bad}")
    return mapped.astype(int)
