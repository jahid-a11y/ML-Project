# Bounded EDA Observations & Dataset Limitations (`STEP-010`)

- **Dataset (`DS001`):** `data/raw/Dengue_Raw_Research_Data_v1.csv` (`1,018` rows × `23` columns; Mendeley Data DOI: `10.17632/t2h5528tc4.1`)
- **Supporting Evidence:** `TAB01_schema_summary.csv`, `TAB02_quality_audit.csv`, `reports/data_quality_v1.md`, `notebooks/01_eda_audit.ipynb`, and `FIG01`–`FIG05`.

## Evidence-Backed Observations

1. **Moderate Class Imbalance & Strong Demographic/Urban Concentration (`FIG01`):**
   `dengue_result` comprises `630` Dengue Positive (`61.89%`) and `388` Dengue Negative (`38.11%`) records (`0` missing). Respondents are predominantly male (`767` / `75.34%` vs `251` / `24.66%` female), urban (`837` / `82.22%` City Corporation vs `96` semi-urban and `85` rural), and heavily concentrated in `Dhaka` (`724` / `71.12%` after canonical cleanup), limiting geographic representativeness outside urban Dhaka-division clusters.

2. **Substantial Numeric Separation in Fever Peak & Systemic Pain Scales (`FIG02`, `FIG04` Panel A):**
   Among `1,004` valid-range temperature entries (`99–107` °F), Dengue-Positive respondents reported higher mean peak temperature (`103.8` °F vs `101.7` °F; Spearman $\rho = 0.73$), higher headache severity (`9.4` vs `7.0`; $\rho = 0.71$), higher muscle pain (`8.3` vs `6.0`; $\rho = 0.65$), more frequent daily vomiting (`2.6` vs `1.0`; $\rho = 0.49$), and higher joint pain (`7.5` vs `6.0`; $\rho = 0.40`). Moderate inter-feature collinearity exists across pain and fever variables (e.g., `muscle_pain` vs `joint_pain` $\rho = 0.61$; `max_temp_clean` vs `headache_severity` $\rho = 0.57$), whereas `age` ($\rho = 0.02$) and `fever_days` ($\rho = 0.10$) show weak monotonic shifts.

3. **Extreme Categorical Separation & Inverse Patterns Requiring Recall-Bias Scrutiny (`FIG04` Panel B, `FIG05`):**
   Three early binary indicators dominate categorical association: `early_appetite_loss` (Cramér's $V = 0.754$; `84.35%` positive when `Yes` vs `1.81%` when `No`, only `5/277` positive among `No`), `early_fatigue` ($V = 0.678$; `79.80%` positive when `Yes` vs `0.87%` when `No`, only `2/231` positive among `No`), and `early_nausea` ($V = 0.461$; `70.92%` vs `5.67%`). Conversely, `early_abdominal_pain` ($V = 0.331$; `40.27%` positive when `Yes` vs `73.97%` when `No`) and `early_diarrhea` ($V = 0.210$; `51.40%` vs `72.01%`) show **lower** observed positivity when reported `Yes`. Because outcomes are self-reported questionnaire responses without lab verification, these sharp splits likely reflect survey recall or differential control-group symptom profiles (e.g., gastroenteritis/non-dengue febrile controls) rather than causal biological protection—and will be audited closely during `S05` XAI.

4. **Non-Random Data Defects That Prohibit Listwise Deletion (`FIG03`, `TAB02`):**
   Raw data ingestion requires `utf-8-sig` due to a leading UTF-8 BOM. `max_temperature_f` contains `14` corrupted/missing values (`12` nulls, `'Munshiganj'` at row `467`, `'8'` at row `264`), of which **`10/14` (`71.4%`) belong to Dengue-Negative records**; dropping those rows would artificially skew prevalence. Meanwhile, `296` `district` values contain trailing whitespace plus casing/spelling variants inflating `18` canonical districts to `28` raw labels, and `10` districts contain `<= 4` records, requiring fold-local rare-category grouping inside `Pipeline`.

5. **Clinical & Methodological Scope Limits (`D04`):**
   Outcomes (`dengue_result`) are survey-recorded rather than verified against hospital NS1/IgM/PCR lab charts; no hematological markers (platelets, WBC, hematocrit) exist in the dataset; and `23` records belong to minors aged `14–17`. Therefore, downstream models must be framed strictly as educational early-screening decision support rather than diagnostic replacements.
