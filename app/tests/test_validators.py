"""Bilingual app validation, fail-closed integrity, parity & headless UI suite (A01-A14)."""

from __future__ import annotations

import copy
import math
from pathlib import Path
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.assets.copy_bilingual import SYNTHETIC_DEMO_PRESETS, UI_COPY
from app.validators import (
    InputValidationError,
    validate_batch_dataframe,
    validate_single_record,
)
from src.data.load_dengue import get_project_root, load_raw_dengue
from src.data.make_split import load_split_indices
from src.inference.predictor import DenguePredictor
from src.models.export_frozen import FROZEN_DIR_REL, FROZEN_JOBLIB_NAME, MODEL_CARD_NAME
from src.preprocessing.schema import PREDICTOR_COLUMNS


def _classic_record() -> dict:
    return copy.deepcopy(SYNTHETIC_DEMO_PRESETS["Classic Suspected Case"]["record"])


def _pure_bengali_record() -> dict:
    return {
        "age": 31,
        "gender": "পুরুষ",
        "district": "Dhaka",
        "area_type": "সিটি কর্পোরেশন / শহর অঞ্চল",
        "ever_dengue": "না",
        "household_dengue_exposure_14d": "নিশ্চিত নই",
        "stagnant_water": "হ্যাঁ",
        "fever_days": 4,
        "max_temperature_f": "103.8",
        "headache_severity": 7,
        "retro_orbital_pain": 8,
        "muscle_pain": 7,
        "joint_pain": 6,
        "vomiting_per_day": 1,
        "early_nausea": "হ্যাঁ",
        "early_rash": "না",
        "early_bleeding": "না",
        "early_abdominal_pain": "না",
        "early_fatigue": "হ্যাঁ",
        "early_appetite_loss": "হ্যাঁ",
        "early_chills": "হ্যাঁ",
        "early_diarrhea": "না",
    }


def test_a01_valid_english_and_bengali_records_with_shap_additivity() -> None:
    predictor = DenguePredictor()
    for rec in (_classic_record(), _pure_bengali_record()):
        clean_df = validate_single_record(rec, temp_not_measured=False)
        assert list(clean_df.columns) == list(PREDICTOR_COLUMNS)
        result = predictor.predict_single(clean_df, include_shap=True)
        assert 0.0 <= result.screening_score <= 1.0
        assert math.isfinite(result.screening_score)
        assert list(result.local_shap.keys()) == list(PREDICTOR_COLUMNS)
        reconstructed = result.base_value + sum(result.local_shap.values())
        assert abs(reconstructed - result.screening_score) < 1e-5


def test_a02_missing_required_field_rejected() -> None:
    rec = _classic_record()
    del rec["fever_days"]
    with pytest.raises(InputValidationError, match="fever_days"):
        validate_single_record(rec)

    batch_df = pd.DataFrame([_classic_record()]).drop(columns=["fever_days"])
    with pytest.raises(InputValidationError, match="fever_days"):
        validate_batch_dataframe(batch_df)


def test_a03_extra_unknown_column_rejected() -> None:
    rec = _classic_record()
    rec["hospital_ward_secret"] = "W9"
    with pytest.raises(InputValidationError, match="hospital_ward_secret"):
        validate_single_record(rec)

    batch_df = pd.DataFrame([_classic_record()])
    batch_df["unexpected_extra"] = 1
    with pytest.raises(InputValidationError, match="unexpected_extra"):
        validate_batch_dataframe(batch_df)


def test_a04_reordered_csv_columns_aligned_identically() -> None:
    predictor = DenguePredictor()
    rows = [
        _classic_record(),
        copy.deepcopy(SYNTHETIC_DEMO_PRESETS["Low-Symptom Mild Case"]["record"]),
        copy.deepcopy(SYNTHETIC_DEMO_PRESETS["Warning-Sign Urgent Case"]["record"]),
    ]
    df_orig = pd.DataFrame(rows)
    reversed_cols = list(reversed(list(PREDICTOR_COLUMNS)))
    df_shuf = df_orig.loc[:, reversed_cols].copy()

    val_orig = validate_batch_dataframe(df_orig)
    val_shuf = validate_batch_dataframe(df_shuf)
    assert list(val_shuf.columns) == list(PREDICTOR_COLUMNS)

    p_orig = predictor.predict_proba_aligned(val_orig)
    p_shuf = predictor.predict_proba_aligned(val_shuf)
    assert float(np.max(np.abs(p_orig - p_shuf))) == 0.0


def test_a05_non_numeric_temperature_rejected() -> None:
    rec = _classic_record()
    rec["max_temperature_f"] = "Munshiganj"
    with pytest.raises(InputValidationError, match="Non-numeric"):
        validate_single_record(rec)


def test_a06_out_of_range_temperature_rejected_unless_not_measured() -> None:
    rec = _classic_record()
    rec["max_temperature_f"] = "8"
    with pytest.raises(InputValidationError, match="95"):
        validate_single_record(rec, temp_not_measured=False)

    rec["max_temperature_f"] = "112.5"
    with pytest.raises(InputValidationError, match="108"):
        validate_single_record(rec, temp_not_measured=False)

    # Explicit opt-in bypasses range parse and triggers imputer path cleanly
    rec["max_temperature_f"] = "Munshiganj"
    clean_missing = validate_single_record(rec, temp_not_measured=True)
    assert pd.isna(clean_missing.loc[0, "max_temperature_f"])
    res = DenguePredictor().predict_single(clean_missing, include_shap=False)
    assert 0.0 <= res.screening_score <= 1.0


def test_a07_nan_and_inf_rejected_unless_temp_not_measured() -> None:
    rec_nan = _classic_record()
    rec_nan["max_temperature_f"] = np.nan
    with pytest.raises(InputValidationError, match="NaN"):
        validate_single_record(rec_nan, temp_not_measured=False)

    rec_inf = _classic_record()
    rec_inf["fever_days"] = float("inf")
    with pytest.raises(InputValidationError, match="NaN|Inf|non-finite"):
        validate_single_record(rec_inf)


def test_a08_dirty_district_whitespace_casing_and_typo_canonicalized() -> None:
    for raw_dist, expected in [("Dhaka ", "Dhaka"), ("gazipur", "Gazipur"), ("  Munsiganj ", "Munshiganj")]:
        rec = _classic_record()
        rec["district"] = raw_dist
        clean_df = validate_single_record(rec)
        assert clean_df.loc[0, "district"] == expected


def test_a09_unseen_district_routed_without_crash() -> None:
    predictor = DenguePredictor()
    for unseen in ("Sylhet", "Bandarban"):
        rec = _classic_record()
        rec["district"] = unseen
        clean_df = validate_single_record(rec)
        assert clean_df.loc[0, "district"] == unseen
        res = predictor.predict_single(clean_df, include_shap=False)
        assert 0.0 <= res.screening_score <= 1.0


def test_a10_clinical_red_flags_trigger_regardless_of_score() -> None:
    predictor = DenguePredictor()
    # Start from low-symptom baseline so ML score stays low, yet red flags must fire
    low_rec = copy.deepcopy(SYNTHETIC_DEMO_PRESETS["Low-Symptom Mild Case"]["record"])
    low_rec["early_bleeding"] = "Yes (হ্যাঁ)"
    low_rec["early_abdominal_pain"] = "Yes (হ্যাঁ)"
    low_rec["vomiting_per_day"] = 3
    clean_df = validate_single_record(low_rec)
    res = predictor.predict_single(clean_df, include_shap=False)
    assert len(res.clinical_red_flags) == 3
    assert any("early_bleeding" in f for f in res.clinical_red_flags)
    assert any("early_abdominal_pain" in f for f in res.clinical_red_flags)
    assert any("vomiting_per_day" in f for f in res.clinical_red_flags)


def test_a11_missing_joblib_fails_closed(tmp_path: Path) -> None:
    missing_artifact = tmp_path / "does_not_exist.joblib"
    with pytest.raises(FileNotFoundError, match="missing"):
        DenguePredictor(joblib_path=missing_artifact)


def test_a12_hash_mismatch_fails_closed(tmp_path: Path) -> None:
    root = get_project_root()
    src_joblib = root / FROZEN_DIR_REL / FROZEN_JOBLIB_NAME
    tampered = tmp_path / FROZEN_JOBLIB_NAME
    raw = bytearray(src_joblib.read_bytes())
    raw[-1] ^= 0xFF
    tampered.write_bytes(bytes(raw))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        DenguePredictor(joblib_path=tampered)


def test_a13_ten_row_pipeline_parity_against_direct_joblib() -> None:
    root = get_project_root()
    raw_df = load_raw_dengue()
    # Strictly sample fixed validation indices (never touch locked SPLIT001 test!)
    val_idx = load_split_indices()["val"][:10]
    X_10 = raw_df.iloc[val_idx].loc[:, list(PREDICTOR_COLUMNS)].copy()

    direct_pipe = joblib.load(root / FROZEN_DIR_REL / FROZEN_JOBLIB_NAME)
    predictor = DenguePredictor()

    direct_probs = direct_pipe.predict_proba(X_10)[:, 1]
    app_probs = predictor.predict_proba_aligned(X_10)

    max_abs_diff = float(np.max(np.abs(direct_probs - app_probs)))
    assert max_abs_diff <= 1e-9

    direct_flags = direct_probs >= predictor.threshold
    app_flags = app_probs >= predictor.threshold
    assert np.array_equal(direct_flags, app_flags)


def test_a14_disclaimer_zero_disk_write_and_headless_streamlit_apptest(tmp_path: Path) -> None:
    # 1. Verify EN and BN UI copy contain explicit non-diagnostic disclaimer
    assert "NOT a Medical Diagnosis" in UI_COPY["en"]["disclaimer_title"]
    assert "রোগ নির্ণয় নয়" in UI_COPY["bn"]["disclaimer_title"]

    # 2. Verify in-memory batch prediction leaves workspace completely clean (zero temp CSVs)
    root = get_project_root()
    before_files = set(root.rglob("*.csv"))
    batch_raw = pd.DataFrame([_classic_record(), copy.deepcopy(SYNTHETIC_DEMO_PRESETS["Low-Symptom Mild Case"]["record"])])
    batch_scored = DenguePredictor().predict_batch(validate_batch_dataframe(batch_raw))
    assert len(batch_scored) == 2
    after_files = set(root.rglob("*.csv"))
    assert before_files == after_files

    # 3. End-to-end headless Streamlit AppTest across all 4 navigation views + bilingual switch + error/alert states
    app_path = str(root / "app" / "app.py")
    at = AppTest.from_file(app_path, default_timeout=45)
    at.run()
    assert not at.exception
    assert len(at.warning) >= 1  # Non-diagnostic disclaimer banner on Home

    # Switch language to Bangla and check Bangla hero renders cleanly
    at.sidebar.radio[0].set_value("bn").run()
    assert not at.exception
    assert any("ডেঙ্গুওয়াচ AI" in m.value for m in at.markdown)

    # Switch language back to English
    at.sidebar.radio[0].set_value("en").run()
    assert not at.exception

    # Navigate to Screening view via sidebar pill button
    nav_screen = [b for b in at.sidebar.button if b.key == "nav_btn_screen"][0]
    nav_screen.click().run()
    assert not at.exception

    # Submit default Classic preset form -> disclaimer + 3 metrics + SHAP plot + Next-Step guidance
    run_btn = [b for b in at.button if UI_COPY["en"]["run_btn"] in b.label][0]
    run_btn.click().run()
    assert not at.exception
    assert len(at.metric) == 3
    assert any("Risk-Increasing Drivers" in i.value for i in at.info)

    # Trigger Warning-Sign Urgent Case preset & submit -> WHO clinical red-flag error banner must show
    urgent_btn = [b for b in at.button if b.label == "Warning-Sign Urgent Case"][0]
    urgent_btn.click().run()
    run_btn = [b for b in at.button if UI_COPY["en"]["run_btn"] in b.label][0]
    run_btn.click().run()
    assert not at.exception
    assert any("URGENT CLINICAL WARNING SIGNS" in e.value for e in at.error)

    # Inject Munshiganj text into Max Temperature field & submit -> clean validation error without crash
    temp_input = [t for t in at.text_input if "Max Temperature" in t.label][0]
    temp_input.set_value("Munshiganj")
    run_btn = [b for b in at.button if UI_COPY["en"]["run_btn"] in b.label][0]
    run_btn.click().run()
    assert not at.exception
    assert any("Input Validation Blocked" in e.value for e in at.error)

    # Navigate to Performance view and verify dynamic EVAL001 state
    nav_perf = [b for b in at.sidebar.button if b.key == "nav_btn_perf"][0]
    nav_perf.click().run()
    assert not at.exception
    if (root / "reports" / "evaluations" / "EVAL001_final_test.json").exists():
        assert any("EVAL001" in s.value for s in at.success)
    else:
        assert any("LOCKED" in i.value for i in at.info)

    # Check Safety view renders cleanly and supports Bangla switch
    nav_safety = [b for b in at.sidebar.button if b.key == "nav_btn_safety"][0]
    nav_safety.click().run()
    assert not at.exception
    assert any("10.17632/t2h5528tc4.1" in m.value for m in at.markdown)
    at.sidebar.radio[0].set_value("bn").run()
    assert not at.exception
    assert any("ক্লিনিক্যাল সতর্কতা" in m.value for m in at.markdown)
    at.sidebar.radio[0].set_value("en").run()

    # Check new Dataset & Team view renders ID-sorted cards (143 < 146 < 258 < 700 < 759) & Provenance expander
    nav_team = [b for b in at.sidebar.button if b.key == "nav_btn_team"][0]
    nav_team.click().run()
    assert not at.exception
    all_md = "\n".join(m.value for m in at.markdown)
    assert "10.17632/t2h5528tc4.1" in all_md
    id_positions = [all_md.index(sid) for sid in ("232-15-143", "232-15-146", "232-15-258", "232-15-700", "232-15-759")]
    assert id_positions == sorted(id_positions)
    assert any("Frozen Pipeline Provenance" in e.label for e in at.expander)
    assert any("Verified Dataset Audit Summary" in e.label for e in at.expander)
    assert len(at.json) >= 1


def test_streamlit_cloud_sys_path_import_safety() -> None:
    """Verify app/app.py does not collide with package `app` when sys.path[0] is app/."""
    root = get_project_root()
    app_dir = root / "app"
    probe = (
        "import sys, runpy; "
        f"sys.path = [{str(app_dir)!r}, {str(root)!r}] + [p for p in sys.path if p not in ({str(app_dir)!r}, {str(root)!r})]; "
        f"runpy.run_path({str(app_dir / 'app.py')!r}, run_name='__main__'); "
        "print('SYS_PATH_OK')"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, check=True)
    assert "SYS_PATH_OK" in proc.stdout
