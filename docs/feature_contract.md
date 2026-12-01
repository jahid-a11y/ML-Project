# Feature & Target Contract (`STEP-012` — `docs/feature_contract.md`)

- **Version:** `v1.0.0` (`2026-12-01`)
- **Dataset (`DS001`):** `data/raw/Dengue_Raw_Research_Data_v1.csv` (SHA-256 `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`)
- **Canonical Python Definition:** [src/preprocessing/schema.py](../src/preprocessing/schema.py)

## 1. Prediction Unit & Target Mapping
- **Prediction Unit:** One bilingual symptom, exposure, and demographic survey record (`22` predictors). No ID column exists in `DS001`; zero-based row indices (`0`–`1017`) and row SHA-256 hashes track split membership only and are **never** fed as features.
- **Target Column (`dengue_result`):**
  - **`1` (Positive Class):** `'Dengue Positive (ডেঙ্গু পজিটিভ)'` (`630` records, `61.89%`)
  - **`0` (Negative Class):** `'Dengue Negative (ডেঙ্গু নেগেটিভ)'` (`388` records, `38.11%`)

## 2. Exact 22-Predictor Contract (Ordered)

| Group | Columns | Raw Dtype / Domain | Normalization & Fold-Local Handling |
|---|---|---|---|
| Numeric Clean (`7`) | `age`, `fever_days`, `headache_severity`, `retro_orbital_pain`, `muscle_pain`, `joint_pain`, `vomiting_per_day` | `int64`; `age` `[14, 71]`, `fever_days` `[0, 16]`, pain `0–10`, vomiting `0–6` | Fold-local `SimpleImputer(strategy='median')`; `StandardScaler()` for LR/KNN/SVM/MLP only |
| Numeric Dirty (`1`) | `max_temperature_f` | `str` (`12` `NaN`, `'Munshiganj'`, `'8'`, valid `99–107` °F) | Coerce non-numeric & out-of-range (`<95.0` or `>108.0` °F) -> `NaN` (`DEC001`), emit `temp_missing_flag`, fold-local median impute |
| Binary Bilingual (`10`) | `gender`, `ever_dengue`, `early_nausea`, `early_rash`, `early_bleeding`, `early_abdominal_pain`, `early_fatigue`, `early_appetite_loss`, `early_chills`, `early_diarrhea` | `Male (পুরুষ)`=`1` / `Female (মহিলা)`=`0`; `Yes (হ্যাঁ)`=`1` / `No (না)`=`0` | Strip whitespace & map via explicit dictionary (accepts full bilingual or canonical English string) |
| 3-Level Bilingual (`3`) | `area_type`, `household_dengue_exposure_14d`, `stagnant_water` | 3 distinct values incl. `'Not sure (নিশ্চিত নই)'` | Strip bilingual parenthetical suffix -> canonical English label -> fold-local `OneHotEncoder(handle_unknown='ignore')` |
| Dirty Geographic (`1`) | `district` | `28` raw strings -> `18` canonical districts | Strip whitespace, title-case, apply `DISTRICT_TYPO_MAP` (`Munsiganj`->`Munshiganj`, `Chadpur`->`Chandpur`, `Kishorganj`->`Kishoreganj`), fold-local `OneHotEncoder(min_frequency=5, handle_unknown='infrequent_if_exist')` |

## 3. Optional Domain Engineered Features (`Set B`, evaluated via CV ablation in `STEP-016`)
Computed strictly row-wise after fold-local numeric imputation (`DengueFeatureEngineer`):
1. `pain_severity_mean` — mean of `headache_severity`, `retro_orbital_pain`, `muscle_pain`, `joint_pain`
2. `early_symptom_count` — integer count (`0–8`) of positive `early_*` symptoms
3. `warning_sign_flag` — `1` if `early_bleeding == 1` OR `early_abdominal_pain == 1` OR `vomiting_per_day >= 3` else `0`
4. `high_fever_flag` — `1` if imputed `max_temperature_f >= 103.0` °F else `0`
5. `exposure_risk_score` — sum (`0–2`) of `household_dengue_exposure_14d == 'Yes'` and `stagnant_water == 'Yes'`
*(Plus `temp_missing_flag` emitted by `DengueCleaner` whenever `max_temperature_f` was missing/corrupted.)*
