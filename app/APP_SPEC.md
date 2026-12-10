# Bilingual Clinical Application Specification (`STEP-037` / `D13`)

- **Codename / UI Title:** DengueWatch AI (DengueSense Clinical Triage Support)
- **Framework Decision (`D13` Resolved):** `Streamlit` (`1.67.0`), executed locally via `streamlit run app/app.py`.
- **Owner (`M5`):** Abdur Rahman Nayeem (`232-15-143`) | **Reviewers:** Rakib Mondol (`M1`), Jahidul Islam (`M2`), Sanzida Akter Nupur (`M4`)
- **Upstream Contract:** [docs/feature_contract.md](../docs/feature_contract.md) (`22` base predictors) & [models/MODEL_FINAL/model_card.json](../models/MODEL_FINAL/model_card.json) (`TUNE-GB`, locked threshold `0.40`).

## 1. Architecture & Data Isolation Guarantees
1. **Fail-Closed Artifact Loading (`src/inference/predictor.py`):** Loads `denguesense_pipeline_v1.joblib` and verifies its exact `SHA-256` against `model_card.json`. Missing or tampered files raise explicit startup errors with zero silent fallback.
2. **Zero Preprocessing Duplication:** `predictor.py` never re-implements imputation, scaling, or OHE transforms; it passes schema-validated 22-column DataFrames directly into the frozen `Pipeline`.
3. **Zero Disk Retention (`A14`):** Single-patient inputs and batch uploaded CSVs are validated and scored strictly in RAM; uploaded user data is never logged or written to disk.

## 2. Five Interface Views (`English` & `বাংলা` Toggle)
1. **Home & Triage Brief:** Healthcare screening workflow, target users (clinic triage & citizens), and prominent medical disclaimer.
2. **Early Dengue Screening:**
   - Complete 22-field bilingual form matching `PREDICTOR_COLUMNS` with canonical options (`Male (পুরুষ)` / `Female (মহিলা)`, `Yes (হ্যাঁ)` / `No (না)`, `'Not sure (নিশ্চিত নই)'` preserved on exposure & stagnant water).
   - Biological bounds enforced (`app/validators.py`): `age [1, 120]`, `fever_days [0, 30]`, `max_temperature_f [95.0, 108.0]` °F (with explicit *"Unknown / Not Measured"* toggle), pain scores `[0, 10]`, `vomiting_per_day [0, 30]`, district whitespace/typo cleanup.
   - 3 one-click **synthetic** demo cases (`Classic Suspected Febrile Case`, `Low-Symptom Case`, `Warning-Sign Triage Case` — zero real patient data).
   - Optional in-memory Batch CSV Screening tab rejecting missing/extra columns, non-numeric `'Munshiganj'`, out-of-range `'8'`, and `NaN`/`Inf` cleanly (`A02`–`A07`).
3. **Screening Result & Local Explanation:**
   - Mandatory medical disclaimer banner displayed prominently before results.
   - Outputs `Screening Flag (Positive / Negative Screening Flag — NOT a medical diagnosis)`, continuous `Model Screening Score`, locked threshold `0.40`, WHO-aligned **Clinical Red-Flag Alert** (`early_bleeding == Yes`, `early_abdominal_pain == Yes`, or `vomiting_per_day >= 3`), and local **22-predictor grouped `SHAP` bar chart**.
4. **Model Performance & Comparison:** Dynamically loads `TAB04`, `TAB05`, `TAB06`, `TAB07`, `TAB08`, and `FIG07`–`FIG13`. Displays **"Held-Out Test (`N = 153`) Pending `S07` `EVAL001`"** cleanly until `EVAL001_final_test.json` exists.
5. **Dataset Scope & Fairness Caveats:** Explains `1,018` Mendeley survey records (`DOI: 10.17632/t2h5528tc4.1`), `71.12%` Dhaka concentration (`-0.0004` no-district sensitivity check), symptom-only scope (no NS1/CBC), and survey recall bias caveats (`early_appetite_loss`, `early_fatigue`).

## 3. Mandatory Safety & Medical Disclaimer Copy
- **English:** *"Screening Support Only — Not a Medical Diagnosis: This tool estimates statistical symptom similarity from a Bangladeshi survey dataset (`N=1,018`) and does not replace NS1/IgM/CBC laboratory testing or qualified physician judgment."*
- **বাংলা:** *"শুধুমাত্র প্রাথমিক স্ক্রিনিং সহায়তা — এটি কোনো চিকিৎসकीय রোগ নির্ণয় নয়: এই সিস্টেমটি একটি জরিপ ডেটাসেটের (`N=1,018`) লক্ষণভিত্তিক পরিসংখ্যানগত ঝুঁকি নির্দেশ করে; এটি কখনোই NS1/IgM/CBC ল্যাব পরীক্ষা বা রেজিস্টার্ড চিকিৎসকের পরামর্শের বিকল্প নয়।"*
