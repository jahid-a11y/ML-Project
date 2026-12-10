# Project Scope & Industry Brief (`T01` / `STEP-001`)

- **Official Project Title:** An Explainable Machine Learning-Based Dengue Risk Prediction and Clinical Decision Support System
- **Working Codename:** DengueSense AI
- **Course:** `CSE431` — Machine Learning *(Exact section/semester: `OPEN` under `D01`)*
- **Instructor:** `Shahriar Shakil`
- **Group:** Group 6
- **Official Final Deadline:** `Friday, 11 December 2026` *(Confirm exact submission hour/portal under `D03`)*
- **Status:** Active (`S01` governance & `S02` execution in progress as of `2026-12-01`).

## Team Roster & Finalized Contributions (5 Members)

| Slot | Full Name | Student ID | Finalized Ownership |
|---|---|---|---|
| `M1` | Sumaiya Islam Trisha | `232-15-700` | Team Lead, Scope & Integration (Problem Identification) |
| `M2` | Jahidul Islam | `232-15-258` | EDA, Data Preprocessing, Model Fit & App Engineering |
| `M3` | Abdur Rahman Nayeem | `232-15-143` | Hyperparameter Tuning & Evaluation Review |
| `M4` | Md. Rakib Mondol | `232-15-146` | Explainability (XAI) & Validation |
| `M5` | Sanzida Akter Nupur | `232-15-759` | Presentation Slides, Project Report & Visualization |

## Healthcare Industry Exploration (`Untitled document.pdf` Sec. 2)

1. **Industry Problem & Significance:** Dengue outbreaks place severe seasonal strain on outpatient and emergency triage facilities across Bangladesh (especially dense urban hubs such as Dhaka, Gazipur, and Narayanganj). Early febrile symptoms overlap with other viral illnesses before lab confirmation (NS1, IgM/IgG, CBC/platelet counts) becomes available, causing triage bottlenecks.
2. **Intended Users & Stakeholders:** Primary-care triage staff, community health clinics, telemedicine intake personnel, public health screening planners, and citizens seeking early symptom guidance (under clear non-diagnostic boundaries).
3. **Proposed ML-Based Solution:** A leakage-safe, bilingual (English/Bengali) tabular ML pipeline trained on `Dengue_Raw_Research_Data_v1.csv` (`1,018` rows, `22` symptom/exposure/demographic predictors) comparing `>=8` classifiers across `>=5` families, tuned via training-only CV and explained via SHAP/LIME/permutation importance.
4. **Expected Industry Benefits & Measurable Outcomes:** Rapid pre-lab triage prioritization targeting high Dengue-Positive Recall/Sensitivity alongside balanced Specificity and ROC-AUC, transparent local symptom attribution, and low-latency screening via an accessible bilingual web interface.
5. **Practical Application:** An interactive Streamlit/web decision-support interface accepting bilingual 22-field inputs, enforcing strict biological input validation, flagging WHO-aligned clinical warning signs (`early_bleeding`, severe vomiting/abdominal pain), displaying local XAI drivers, and showing a prominent non-diagnostic disclaimer.

## Binding Scope Boundaries

- **Prediction Unit & Target:** One tabular symptom/exposure record (`22` predictors); target `dengue_result` mapped to `1 = Dengue Positive (ডেঙ্গু পজিটিভ)` (`630`, `61.89%`) and `0 = Dengue Negative (ডেঙ্গু নেগেটিভ)` (`388`, `38.11%`).
- **Explicit Exclusions:** Not a medical device; does not replace NS1/IgM/PCR lab testing or physician judgment; collects zero real patient PII in the classroom app; no clinical generalization claim beyond the verified sample limits (`71.12%` Dhaka concentration, symptom-only inputs).
