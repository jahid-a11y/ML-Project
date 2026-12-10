# `APP001` — Bilingual Clinical App Validation, Parity & Clean-Run Evidence (`STEP-042` / `G07`)

**Date:** `2026-12-10`  
**Stage / Gate:** `S06` (`STEP-037`–`STEP-042`) → Exit Gate `G07` (`PASS`)  
**Frozen Pipeline:** `models/MODEL_FINAL/denguesense_pipeline_v1.joblib` (`TUNE-GB`, `denguesense_pipeline_v1`, operating threshold `0.40`, SHA-256 `24500057138fa5db3853d8bbbfd7fc074c231d81fcbad604975c50aae8c05737`)  
**Held-Out Test Lock Check:** `SPLIT001` `test` partition (`N = 153`) remained **100% locked / untouched** throughout all `S06` verification runs (`EVAL001` reserved strictly for `S07`).

---

## 1. Automated `pytest` & Headless `Streamlit` Verification Summary

Executed `.\.venv\Scripts\python.exe -m pytest -v` (discovering both `app/tests/test_validators.py` and `tests/`):
- **Result:** **`34 passed in 6.97s`** (`14/14` `A01`–`A14` app tests + `20/20` repository pipeline/unit tests).
- **Live Server Smoke Check:** `streamlit run app/app.py --server.headless true --server.port 8599` returned **`HTTP 200` (`ok`)** at `/_stcore/health` with zero runtime errors or deprecation warnings.
- **Headless Multi-View UI Run (`AppTest.from_file("app/app.py")`)**: Verified `1. Home`, `2. Screening` (default preset submit + `Warning-Sign Urgent Case` red-flag banner + `'Munshiganj'` temp rejection error state), `3. Performance` (displaying `"LOCKED / Pending Stage S07"`), `4. Dataset Scope & Caveats`, and live `English` / `বাংলা` toggle with zero unhandled exceptions.

---

## 2. Appendix E.2 Validation Matrix Results (`A01`–`A14`)

| Case | Condition Tested | Outcome | Verification Proof |
|---|---|---|---|
| `A01` | Valid EN (`"Classic Suspected Case"`) & standalone Bengali (`"পুরুষ"`, `"হ্যাঁ"`, `"না"`, `"নিশ্চিত নই"`, `"সিটি কর্পোরেশন / শহর অঞ্চল"`) inputs | **PASS** | Validated `22` `PREDICTOR_COLUMNS`; finite score in `[0, 1]`; grouped 22-feature probability-space SHAP additivity `< 1e-5` |
| `A02` | Missing required column (`fever_days` omitted in single dict & batch CSV) | **PASS** | `InputValidationError` raised naming `fever_days` before model execution |
| `A03` | Unexpected extra column (`hospital_ward_secret` / `unexpected_extra`) | **PASS** | `InputValidationError` raised rejecting uncontracted columns |
| `A04` | Shuffled CSV column order (reversed 22 predictors) | **PASS** | Aligned by `PREDICTOR_COLUMNS`; batch predictions identical (`max_abs_diff = 0.0`) |
| `A05` | Non-numeric temperature (`'Munshiganj'`) | **PASS** | Explicitly rejected with `InputValidationError` (`Non-numeric entry`) rather than silent coercion |
| `A06` | Out-of-range temperature (`'8'` and `'112.5'` °F) vs explicit `temp_not_measured=True` | **PASS** | Rejected `[95, 108]` violations cleanly; explicit opt-in maps to `np.nan` and routes through fold-local median imputer |
| `A07` | Non-finite numeric inputs (`np.nan`, `inf`) | **PASS** | Rejected cleanly unless temperature opt-in explicitly active |
| `A08` | Dirty district whitespace/casing/typo (`'Dhaka '`, `'gazipur'`, `'  Munsiganj '`) | **PASS** | Canonicalized deterministically (`'Dhaka'`, `'Gazipur'`, `'Munshiganj'`) matching `DEC002` |
| `A09` | Rare / unseen district (`'Sylhet'`, `'Bandarban'`) | **PASS** | Routed safely through `OneHotEncoder(handle_unknown="infrequent_if_exist")` without crash |
| `A10` | Deterministic WHO clinical red flags (`early_bleeding`, `early_abdominal_pain`, `vomiting_per_day >= 3`) | **PASS** | Triggered prominent emergency alert banner on low-ML-score record as well as urgent case preset |
| `A11` | Missing `.joblib` artifact path | **PASS** | `DenguePredictor` fails closed with `FileNotFoundError` |
| `A12` | Tampered `.joblib` bytes (single-byte flip) | **PASS** | `DenguePredictor` fails closed with `ValueError` (`SHA-256 mismatch`) |
| `A13` | 10-row fixed validation inference parity (direct `joblib.load` vs `DenguePredictor`) | **PASS** | `MAX_ABS_DIFF = 0.0` (`<= 1e-9`), identical classification flags (`10/10`) |
| `A14` | EN/BN non-diagnostic disclaimers + zero disk write during batch CSV scoring | **PASS** | Notice visible on Home & Screening result views; `rglob("*.csv")` invariant before/after in-memory batch scoring |

---

## 3. `A13` Exact 10-Row Pipeline Parity Table (`SPLIT001` `val[:10]`)

All 10 rows come strictly from the pre-existing `SPLIT001` **validation** partition (`test` partition remains untouched):

| `SPLIT001` Row Index | Direct `joblib` `P(Pos)` | `DenguePredictor` `P(Pos)` | `abs_diff` | Screening Flag (`>= 0.40`) | Deterministic Red Flags |
|---:|---:|---:|---:|---|---:|
| `1` | `0.974707` | `0.974707` | `0.00e+00` | `True` | `1` |
| `2` | `0.985610` | `0.985610` | `0.00e+00` | `True` | `2` |
| `4` | `0.900820` | `0.900820` | `0.00e+00` | `True` | `2` |
| `30` | `0.999740` | `0.999740` | `0.00e+00` | `True` | `0` |
| `32` | `0.997000` | `0.997000` | `0.00e+00` | `True` | `1` |
| `34` | `0.995461` | `0.995461` | `0.00e+00` | `True` | `1` |
| `35` | `0.007418` | `0.007418` | `0.00e+00` | `False` | `2` |
| `37` | `0.010315` | `0.010315` | `0.00e+00` | `False` | `0` |
| `40` | `0.990692` | `0.990692` | `0.00e+00` | `True` | `2` |
| `44` | `0.035638` | `0.035638` | `0.00e+00` | `False` | `1` |

*Clinical Observation:* Validation rows `35` (`P = 0.0074`) and `44` (`P = 0.0356`) sit well below the `0.40` screening threshold yet exhibit deterministic WHO red flags (`2` and `1` flags respectively), confirming the safety value of pairing rule-based clinical warning checks alongside ML probability screening (`A10`).

---

## 4. Clean-Environment Verification & Launch Commands

```powershell
# 1. Verify full automated & app suite (34 tests across tests/ and app/tests/)
.\.venv\Scripts\python.exe -m pytest -v

# 2. Launch bilingual Streamlit Clinical Decision Support Web App locally
.\.venv\Scripts\streamlit.exe run app/app.py
```

*Note for fresh clone without committed binary `.joblib` (`models/MODEL_FINAL/` excluded or local):* run `.\.venv\Scripts\python.exe -m src.models.export_frozen` once to materialize `denguesense_pipeline_v1.joblib` verified against `models/MODEL_FINAL/model_card.json` before launching `streamlit run app/app.py`.
