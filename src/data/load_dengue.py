"""Read-only deterministic loader and validator for Dengue_Raw_Research_Data_v1.csv (DS001)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import pandas as pd

EXPECTED_RAW_SHA256 = "2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31"
EXPECTED_SHAPE = (1018, 23)
RAW_DATA_RELPATH = Path("data") / "raw" / "Dengue_Raw_Research_Data_v1.csv"
TARGET_COLUMN = "dengue_result"

EXPECTED_COLUMNS: tuple[str, ...] = (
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
    "dengue_result",
)

EXPECTED_TARGET_LABELS: frozenset[str] = frozenset(
    {
        "Dengue Positive (ডেঙ্গু পজিটিভ)",
        "Dengue Negative (ডেঙ্গু নেগেটিভ)",
    }
)


def get_project_root() -> Path:
    """Return the repository root resolved relative to this module."""
    return Path(__file__).resolve().parents[2]


def compute_sha256(file_path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 checksum for a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_raw_checksum(file_path: Path, expected_sha256: str = EXPECTED_RAW_SHA256) -> str:
    """Verify immutable raw dataset bytes against expected SHA-256 checksum."""
    if not file_path.exists():
        raise FileNotFoundError(f"Raw dataset missing at expected path: {file_path}")
    actual = compute_sha256(file_path)
    if actual != expected_sha256:
        raise ValueError(
            f"Raw dataset SHA-256 mismatch for {file_path}: expected {expected_sha256}, got {actual}"
        )
    return actual


def validate_raw_schema(df: pd.DataFrame) -> None:
    """Assert exact DS001 shape, column order (post UTF-8 BOM strip), and target classes."""
    if df.shape != EXPECTED_SHAPE:
        raise ValueError(f"Unexpected dataset shape {df.shape}; expected {EXPECTED_SHAPE}")
    actual_cols = tuple(df.columns.tolist())
    if actual_cols != EXPECTED_COLUMNS:
        raise ValueError(f"Schema mismatch.\nExpected: {EXPECTED_COLUMNS}\nActual:   {actual_cols}")
    if df[TARGET_COLUMN].isna().any():
        raise ValueError(f"Target column '{TARGET_COLUMN}' contains missing values.")
    actual_targets = frozenset(df[TARGET_COLUMN].unique().tolist())
    if actual_targets != EXPECTED_TARGET_LABELS:
        raise ValueError(
            f"Unexpected target labels: {sorted(actual_targets)}; expected {sorted(EXPECTED_TARGET_LABELS)}"
        )


def load_raw_dengue(
    path: Path | None = None,
    *,
    verify_hash: bool = True,
    verify_schema: bool = True,
) -> pd.DataFrame:
    """Load DS001 read-only using UTF-8-SIG (stripping UTF-8 BOM) with optional integrity checks."""
    target_path = Path(path) if path is not None else get_project_root() / RAW_DATA_RELPATH
    if verify_hash:
        verify_raw_checksum(target_path)
    elif not target_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {target_path}")

    # DS001 begins with UTF-8 BOM (\xef\xbb\xbf); utf-8-sig prevents '\ufeffage' header corruption.
    df = pd.read_csv(target_path, encoding="utf-8-sig", keep_default_na=True)
    if verify_schema:
        validate_raw_schema(df)
    return df


if __name__ == "__main__":
    raw_path = get_project_root() / RAW_DATA_RELPATH
    sha = verify_raw_checksum(raw_path)
    frame = load_raw_dengue(raw_path, verify_hash=False, verify_schema=True)
    print(f"DS001 verified successfully | path={raw_path} | sha256={sha} | shape={frame.shape}")
