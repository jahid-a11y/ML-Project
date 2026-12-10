# Held-Out Test Error Analysis, Uncertainty & Scope Limits (`EVAL001` / `STEP-045`)

- **Evaluation ID:** `EVAL001` (`2026-12-10`)
- **Primary Evaluators:** Abdur Rahman Nayeem (`232-15-143`, Evaluation Review) & Md. Rakib Mondol (`232-15-146`, XAI & Validation)
- **Frozen Model:** `TUNE-GB` (`models/MODEL_FINAL/denguesense_pipeline_v1.joblib`, operating threshold `0.40`, SHA-256 `24500057138fa5db3853d8bbbfd7fc074c231d81fcbad604975c50aae8c05737`)

---

## 1. Single-Shot Held-Out Test Performance Summary (`SPLIT001` Test, `N = 153`)

Across the previously untouched held-out test partition (`95` Dengue Positive / `62.09%`, `58` Dengue Negative / `37.91%`), `TUNE-GB` achieved:

| Metric | 5-Fold Train CV (`N=712`) | Validation (`N=153`) | **Held-Out Test (`N=153`)** | Test 95% Bootstrap CI (`10,000` resamples) |
|---|---:|---:|---:|---|
| Confusion Counts (`TP/FP/FN/TN`) | — | `95 / 2 / 0 / 56` | **`93 / 1 / 2 / 57`** | Exact counts (`TP+FP+FN+TN = 153`) |
| Accuracy | `0.9733` | `0.9869` | **`0.9804`** (`150/153`) | `[0.9542, 1.0000]` |
| Positive Precision (PPV) | — | `0.9794` | **`0.9894`** (`93/94`) | `[0.9681, 1.0000]` |
| Positive Recall (Sensitivity) | `0.9795` | `1.0000` | **`0.9789`** (`93/95`) | `[0.9474, 1.0000]` |
| Specificity | `0.9632` | `0.9655` | **`0.9828`** (`57/58`) | `[0.9483, 1.0000]` |
| Positive F1 | `0.9784` | `0.9896` | **`0.9841`** | `[0.9630, 1.0000]` |
| ROC-AUC | `0.9951` | `0.9989` | **`0.9955`** | `[0.9873, 1.0000]` |
| PR-AUC | — | `0.9993` | **`0.9972`** | `[0.9921, 1.0000]` |
| Brier Score | `0.0204` | `0.0127` | **`0.0214`** | `[0.0057, 0.0421]` |

**Generalization Verdict:** Held-out ROC-AUC (`0.9955`) matches 5-Fold Train CV ROC-AUC (`0.9951`, $\Delta = +0.0004$) with zero signs of validation leakage or tuning overfit. Descriptive comparison against default baselines (`TAB06b`) confirms consistent ranking across tree ensembles and kernels without altering the frozen `TUNE-GB` selection.

---

## 2. Case-by-Case Inspection of Held-Out Misclassifications (`2 FN` + `1 FP`)

All 3 misclassified records out of `153` occurred in Dhaka urban adults and reveal vital clinical insights:

1. **False Negative #1 (`SPLIT001` Row `#559`, True = Positive `1`, `P(Positive) = 0.0788`):**
   - Profile: Age `23`, Dhaka, mild temperature **`101°F`**, `retro_orbital_pain = 0`, moderate `muscle_pain = 5`, **`vomiting_per_day = 3`**, `early_appetite_loss = Yes`, `early_fatigue = Yes`.
   - **Clinical Mitigation Verified:** Although mild fever + zero retro-orbital pain dropped the statistical ML score below threshold (`0.0788 < 0.40`), our Streamlit clinical guardrail **deterministically flags `vomiting_per_day = 3 >= 3`** and issues an urgent WHO-aligned physician review alert regardless of ML probability (`A10`).
2. **False Negative #2 (`SPLIT001` Row `#854`, True = Positive `1`, `P(Positive) = 0.2041`):**
   - Profile: Age `36`, Dhaka, moderate fever `102°F`, headache `7`, retro-orbital pain `6`, muscle pain `7`, `vomiting_per_day = 1`, `early_appetite_loss = Yes`, `early_fatigue = Yes`.
   - **Root Cause:** Lower peak fever (`102°F` vs `>=103°F` in most dengue positives) and lower pain intensity pushed predicted probability to `0.2041`, highlighting why mild/atypical febrile presentations still require NS1/CBC laboratory confirmation rather than rule-out by ML alone.
3. **False Positive #1 (`SPLIT001` Row `#893`, True = Negative `0`, `P(Positive) = 0.9704`):**
   - Profile: Age `40`, Dhaka, fever `102°F`, severe headache `10`, **`early_abdominal_pain = Yes`**, **`vomiting_per_day = 3`**, `early_fatigue = Yes`, `early_appetite_loss = Yes`.
   - **Root Cause:** Patient presents with a full dengue-like febrile illness plus two WHO warning signs (`abdominal pain` + `vomiting 3/day`), illustrating viral-mimic clinical overlap where triage escalation is medically cautious even when self-reported dengue result was negative.

---

## 3. Subgroup Parity & Small-Sample Uncertainty (`TAB07_subgroup_checks.csv`)

- **No Geographical Collapse Outside Dhaka:** On `Non-Dhaka` test cases (`n = 42`), `TUNE-GB` achieved `1.0000` ROC-AUC (`26/26` TP, `16/16` TN) vs `0.9941` inside `Dhaka` (`n = 111`), matching the S05 no-district ablation (`-0.0004` CV AUC drop).
- **Gender & Urbanicity Balance:** `Female` (`n = 30`) and `Semi-urban / Rural` (`n = 30`) strata both recorded `1.0000` accuracy/sensitivity/specificity; `Male` (`n = 123`) achieved `0.9756` accuracy and `0.9943` ROC-AUC.
- **Imputed Temperature Note:** All `14` missing/defective `max_temperature_f` rows in `DS001` reside inside `train` / `val` under random stratified sampling, leaving `0` missing-temperature test rows in `SPLIT001` (`Imputed / Missing Temp: n = 0` logged transparently).
- **Small-Sample Bootstrap Bounds:** While point sensitivity is `97.89%`, single-split `N = 153` yields 95% confidence bounds down to `94.74%` sensitivity and up to `0.0421` Brier score; multi-hospital prospective external validation remains essential before real-world deployment (`S08`).

---

## 4. Documented Deployment & Methodological Limitations

1. **Self-Reported Questionnaire Gold Standard (`D04`):** Survey labels lack independent hospital PCR/NS1/IgM assay linkage and may suffer recall differences (`early_appetite_loss`, `early_fatigue`).
2. **Symptom-Only Scope:** Absence of platelet counts, WBC, and hematocrit restricts triage strictly to pre-lab symptom screening.
3. **Urban & Temporal Skew:** `71.12%` Dhaka dominance and single cross-sectional collection window (no longitudinal seasonal outbreak wave split) constrain external transportability.
4. **Adolescent Subgroup Governance:** Cohort contains `23` minor respondents aged `14–17` (`2.26%`), requiring ethics/consent clearance prior to any post-course clinical research (`S08`).
