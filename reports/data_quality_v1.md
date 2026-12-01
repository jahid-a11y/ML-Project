# Data Quality Audit Report v1 (`T04` / `STEP-007`–`008`)

- **Dataset (`DS001`):** `data/raw/Dengue_Raw_Research_Data_v1.csv`
- **Verified SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`
- **Dimensions:** `1018` rows × `23` columns (`22` predictors + `1` target `dengue_result`; `0` ID columns)
- **Encoding:** UTF-8 with BOM (`\xef\xbb\xbf`); parsed cleanly via `encoding='utf-8-sig'`
- **Target Balance:** `Dengue Positive (ডেঙ্গু পজিটিভ)` = **630** (61.89%) | `Dengue Negative (ডেঙ্গু নেগেটিভ)` = **388** (38.11%)
- **Duplicates:** Exact rows = `0` | Stripped 22-feature vectors = `0`

## Critical Findings Summary

1. **Dirty `max_temperature_f` (`14` affected rows):** Contains `12` nulls, `1` text entry `'Munshiganj'` (row `467`), and `1` implausible numeric `'8'` (row `264`). Critically, `{'Dengue Negative (ডেঙ্গু নেগেটিভ)': 10, 'Dengue Positive (ডেঙ্গু পজিটিভ)': 4}` shows **10 of 14** defective temperature rows are `Dengue Negative`, proving listwise row deletion would distort class prevalence!
2. **Dirty `district` (`28` -> `18` canonical districts):** `296` entries carry trailing whitespace, alongside `'gazipur'`, `'Munsiganj'`, `'Chadpur'`, and `'Kishorganj'`. Top 5 canonical counts: `{'Dhaka': 724, 'Gazipur': 108, 'Narayanganj': 76, 'Faridpur': 38, 'Munshiganj': 20}` (`Dhaka` alone = `71.12%`).
3. **Edge Durations & Minors:** `fever_days == 0` appears in `2` rows (`73`, `311`); `fever_days >= 15` appears in `7` rows; `age` spans `14`–`71` with `23` respondents under 18 (`14–17`).

## Full Audit Table (`TAB02_quality_audit.csv`)

| ID | Column | Finding | Count | % of 1,018 | Evidence / Indices | Planned Action |
|---|---|---|---:|---:|---|---|
| QA-01 | `max_temperature_f` | Explicit NaN missing temperature values | 12 | 1.18% | `[13, 165, 226, 265, 306, 311, 401, 505, 539, 553, 888, 941]` | Retain rows; impute median + missing indicator inside training CV folds (DEC001) |
| QA-02 | `max_temperature_f` | Non-numeric misplaced city string ('Munshiganj') | 1 | 0.10% | `[467]` | Coerce non-numeric to NaN prior to fold-local median imputation (DEC001) |
| QA-03 | `max_temperature_f` | Physically implausible numeric value ('8' F, outside [95, 108]) | 1 | 0.10% | `[264]` | Sanitize values outside [95.0, 108.0] F to NaN prior to fold-local imputation (DEC001) |
| QA-04 | `district` | Leading/trailing whitespace inflation (28 raw -> 20 stripped strings) | 296 | 29.08% | `e.g. 'Dhaka ' (202), 'Gazipur ' (41), 'Narayanganj ' (22)` | Apply deterministic strip + title-case + spelling dictionary (DEC002) |
| QA-05 | `district` | Casing & spelling variants ('gazipur', 'Munsiganj', 'Chadpur', 'Kishorganj') | 4 | 0.39% | `gazipur(1), Munsiganj(1), Chadpur(1), Kishorganj(1)` | Map canonical spellings + fold-local OHE min_frequency grouping for rare districts (DEC002) |
| QA-06 | `district` | Extreme geographic skew & sparse districts (Dhaka=724; 10 districts <=4 rows) | 724 | 71.12% | `Canonical unique=18; Dhaka=724` | Evaluate CV sensitivity with/without district; state regional limit in Report Sec. 14 |
| QA-07 | `fever_days` | Zero fever duration edge records (fever_days == 0) | 2 | 0.20% | `[73, 311]` | Retain by default; verify stability via training-CV sensitivity run (DEC003) |
| QA-08 | `fever_days` | Extended fever duration >=15 days (15-16 days) | 8 | 0.79% | `[35, 50, 58, 246, 264, 312, 341, 370]` | Retain legitimate prolonged fever responses (DEC003) |
| QA-09 | `age` | Adolescent respondents under age 18 (ages 14-17) | 23 | 2.26% | `[14, 14, 14, 15, 15, 15, 16, 16, 16, 16]` | Verify survey ethics/de-identification under D04 & gate post-course S08 accordingly |
| QA-10 | `ALL` | Exact duplicate rows & stripped 22-feature duplicates | 0 | 0.00% | `exact=0, stripped=0, feature_vectors=0` | Zero duplicates observed; track row indices + SHA-256 in SPLIT001 |
