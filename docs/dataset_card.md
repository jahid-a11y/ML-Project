# Dataset Card (`T03` / `STEP-005` — `docs/dataset_card.md`)

## 1. Dataset Identity & Provenance (`D04`)
- **Official Title:** *Early Detection of Dengue Infection Using Machine Learning: A Survey Dataset from Bangladesh*
- **Authors:** Md Niazul Islam Naim and Abir Hasan
- **Publisher / Platform:** Mendeley Data (Version 1)
- **Official DOI:** `10.17632/t2h5528tc4.1` ([https://doi.org/10.17632/t2h5528tc4.1](https://doi.org/10.17632/t2h5528tc4.1))
- **Official URL:** [https://data.mendeley.com/datasets/t2h5528tc4/1](https://data.mendeley.com/datasets/t2h5528tc4/1)
- **Access & Retrieval Date:** Verified `2026-12-01` (supplied by Group 6 from Mendeley Data)
- **Raw File Used (`DS001`):** `data/raw/Dengue_Raw_Research_Data_v1.csv` (`399,546` bytes; SHA-256 `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`; UTF-8 with BOM `\xef\xbb\xbf`)
- **License / Terms:** Open-access Mendeley Data terms (Creative Commons — verify exact CC BY 4.0 badge text on landing page before external republication; confirm local/Git tracking authorized for public course repo `https://github.com/jahid-a11y/ML-Project.git` under `D14`)

> **Why `Dengue_Raw_Research_Data_v1.csv` instead of `Dengue_Cleaned_Research_Data_v1.csv`?**
> Mendeley Data also hosts a pre-cleaned CSV with global median temperature fills. To satisfy strict zero-leakage governance (`Untitled document.pdf` Sec. 3.B), Group 6 deliberately ingests the immutable **raw** file (`Dengue_Raw_Research_Data_v1.csv`), executes deterministic string/range sanitization, and performs learned median imputation **strictly inside training CV folds**.

## 2. Collection Methodology & Population Boundaries
- **Collection Instrument:** Bilingual (English + Bengali) **Google Forms** questionnaire administered in Bangladesh.
- **Sample Size & Shape:** `1,018` questionnaire records × `23` columns (`22` candidate predictors + `1` target `dengue_result`; `0` explicit ID columns).
- **Target Outcome (`dengue_result`):** Self-reported / survey-recorded dengue test outcomes (`Dengue Positive (ডেঙ্গু পজিটিভ)` = `630` [`61.89%`], `Dengue Negative (ডেঙ্গু নেগেটিভ)` = `388` [`38.11%`]). **Outcomes have not been independently cross-verified against hospital laboratory records.**
- **Demographic & Geographic Skew:**
  - `gender`: `767` Male (`75.34%`) vs `251` Female (`24.66%`).
  - `area_type`: `837` City Corporation / Urban (`82.22%`), `96` Municipality / Semi-urban (`9.43%`), `85` Village / Rural (`8.35%`).
  - `district`: Heavy concentration in `Dhaka` (`724/1018` = `71.12%`), followed by `Gazipur` (`108`), `Narayanganj` (`76`), `Faridpur` (`38`), and long-tail smaller counts across ~`14` other districts.
  - `age`: `14`–`71` years (mean `34.12`, SD `11.09`), including `23` adolescent respondents aged `14–17`.

## 3. Feature Schema Summary (22 Predictors + 1 Target)
- **Demographics (`4`):** `age` (numeric), `gender` (binary bilingual), `district` (dirty categorical string), `area_type` (3-level bilingual).
- **History & Environmental Exposure (`3`):** `ever_dengue` (binary bilingual), `household_dengue_exposure_14d` (3-level incl. `'Not sure'`), `stagnant_water` (3-level incl. `'Not sure'`).
- **Fever & Quantitative Symptoms (`7`):** `fever_days` (int `0`–`16`), `max_temperature_f` (dirty string: `12` nulls, `'Munshiganj'`, `'8'`, plus `1,004` values `99`–`107` °F), `headache_severity` (`0`–`10`), `retro_orbital_pain` (`0`–`10`), `muscle_pain` (`0`–`10`), `joint_pain` (`0`–`10`), `vomiting_per_day` (`0`–`6`).
- **Early Symptoms (Days 1–3, `8` binary bilingual):** `early_nausea`, `early_rash`, `early_bleeding`, `early_abdominal_pain`, `early_fatigue`, `early_appetite_loss`, `early_chills`, `early_diarrhea`.
- **Target (`1`):** `dengue_result` (`1 = Dengue Positive`, `0 = Dengue Negative`).

## 4. Known Data-Quality & Methodological Limitations
1. **Self-report & recall bias:** All predictors and `dengue_result` originate from Google Forms survey self-reports; sharp univariate separation on `early_fatigue` (`79.80%` vs `0.87%`) and `early_appetite_loss` (`84.35%` vs `1.81%`) may reflect retrospective symptom recall bias.
2. **Free-text / form-entry artifacts:** `296` `district` values contain trailing whitespace plus casing/spelling variants (`28` raw strings -> `18` canonical districts); `max_temperature_f` contains `'Munshiganj'` (row `467`) and `'8'` (row `264`) alongside `12` missing entries.
3. **No laboratory blood markers:** Platelet count, WBC, hematocrit, NS1 antigen, and IgM/IgG titers are not present in this dataset.
4. **Geographic & age-group skew:** `71.12%` Dhaka concentration limits direct generalization to rural clinics; minor respondents (`age 14–17`, `n=23`) require strict ethical compliance for any post-course study (`S08`).
