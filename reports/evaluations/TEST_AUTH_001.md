# Held-Out Test Authorization Note: `TEST_AUTH_001` (`STEP-043`)

- **Authorization Timestamp:** `2026-12-10`
- **Authorized Evaluators:** Abdur Rahman Nayeem (`232-15-143`, Tuning & Eval Review) & Md. Rakib Mondol (`232-15-146`, Validation), with full Group 6 sign-off
- **Prerequisites Verified:**
  - `G06` **PASS:** `TUNE-GB` (`denguesense_pipeline_v1.joblib`) frozen at operating threshold `0.40`
  - `G07` **PASS:** Bilingual Streamlit app (`app/`) passed `A01`–`A14` (`35/35` pytest, `MAX_ABS_DIFF = 0.0`)

## Frozen Artifact Checksums Prior to Single Test Execution

| Artifact | Path | Expected Checksum / Contract | Status |
|---|---|---|---|
| Raw Cohort (`DS001`) | `data/raw/Dengue_Raw_Research_Data_v1.csv` | SHA-256 `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31` (`1018 x 23`) | Locked |
| Partition (`SPLIT001`) | `reports/splits/SPLIT001.csv` | SHA-256 `c894faee70d12635f62f0d2c9a5d6b555f59c8efe4930b7eba1bc1e760e36674` (`712 / 153 / 153`) | Locked |
| Frozen Model | `models/MODEL_FINAL/denguesense_pipeline_v1.joblib` | SHA-256 `24500057138fa5db3853d8bbbfd7fc074c231d81fcbad604975c50aae8c05737` | Locked |
| Operating Threshold | `models/MODEL_FINAL/model_card.json` | `0.40` (Positive Class = `1`) | Locked |

**Hard Binding Rule:** Execute `python -m src.evaluation.eval_final` **exactly once** on `SPLIT001["test"]` (`N = 153`). No model selection, hyperparameter edits, or threshold adjustments may occur after inspecting `EVAL001`.
