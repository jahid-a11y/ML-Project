# DENGUESENSE AI — RESEARCH OPERATING SYSTEM

## Cover page

**Official course title:** An Explainable Machine Learning-Based Dengue Risk Prediction and Clinical Decision Support System *(Working repo/system codename: DengueSense AI)*\
**Course / Instructor / Group:** `CSE431` — Machine Learning | Instructor: `Shahriar Shakil` | **Group 6** | **Final Deadline:** `Friday, 11 December 2026`\
**Project type:** Healthcare industry-oriented machine-learning coursework and educational decision-support prototype\
**Primary dataset:** `Dengue_Raw_Research_Data_v1.csv` from Mendeley Data (*Early Detection of Dengue Infection Using Machine Learning: A Survey Dataset from Bangladesh*, DOI: `10.17632/t2h5528tc4.1`, `1,018` records × `23` columns; `22` predictors + `1` target `dengue_result`)\
**Version / date:** `v1.2.0` / `2026-12-01`\
**Status:** Governance baseline updated with `CSE431`, Instructor `Shahriar Shakil`, `Friday, 11 December 2026` final deadline, Mendeley Data provenance (`D04`), and public GitHub tracking (`D14`); execution of `S01`–`S02` actively underway\
**Team:** Five students (`M1` Rakib Mondol `232-15-146`; `M2` Jahidul Islam `232-15-258`; `M3` Sumaiya Islam Trisha `232-15-700`; `M4` Sanzida Akter Nupur `232-15-759`; `M5` Abdur Rahman Nayeem `232-15-143`)\
**Operational owner:** `M1` (Rakib Mondol) coordinates team records; every work package has a distinct accountable owner and independent reviewer\
**Scientific authority:** Latest instructor rubric/announcement, then supplied detailed project specification (`Untitled document.pdf`), then verified properties of `Dengue_Raw_Research_Data_v1.csv`\
**Execution companion:** [DengueSense Project Execution Blueprint](./DENGUESENSE_PROJECT_EXECUTION_BLUEPRINT.md)\
**Intended output:** Reproducible comparison of at least eight tabular classifiers across at least five algorithm families, hyperparameter tuning of at least three models, explainability evidence (SHAP/LIME/feature importance), a working industry-oriented application using a saved fitted preprocessing-plus-model pipeline, a 17-section PDF report, and a 10-topic presentation\
**Clinical & industry boundary:** Educational/research early-screening triage prototype; NOT a medical device; NOT validated for clinical diagnosis, laboratory confirmation replacement (NS1/IgM/PCR), prognosis, or treatment prescription

The official title includes "Dengue Risk Prediction and Clinical Decision Support System" to reflect the Healthcare industry-exploration prototype scope. Those terms do **not** grant medical-device or clinical diagnostic authority; the working system is restricted to patterns learned from `Dengue_Raw_Research_Data_v1.csv` and must display a prominent non-diagnostic disclaimer on every user-facing prediction view.

## Version history

| Version | Date | Change | Approval state |
|---|---|---|---|
| v1.0.0 | 2026-12-01 | Initial governance baseline constructed from `Untitled document.pdf`, direct read-only inspection of `Dengue_Raw_Research_Data_v1.csv`, and structural alignment with reference templates | Planning baseline |
| v1.1.0 | 2026-12-01 | Recorded official title, Group 6, Course: Machine Learning, and 5-member roster (`M1`–`M5`); initialized `STEP-001`–`STEP-004` repository & registry files | Superseded by v1.2.0 |
| v1.2.0 | 2026-12-01 | Recorded `CSE431`, Instructor `Shahriar Shakil`, Final Deadline `Friday, 11 December 2026` (`01–11 Dec` stage targets), Mendeley Data DOI `10.17632/t2h5528tc4.1` (`D04`), and public GitHub tracking (`D14`: `https://github.com/jahid-a11y/ML-Project.git`) | Active working baseline; `D02` & minor `D03` clarifications await signoff |

Record author, date, reason, evidence, affected `D`/`STEP`/`G` IDs, reviewer, and approval for every revision. Editorial fixes do not alter scientific commitments; any target, cleaning, split, feature-engineering, metric, model-selection, or threshold change requires a version increment and downstream gate reassessment.

## Table of contents

[Executive summary](#executive-summary)
1. [Project constitution, source authority and scope](#os-01)
2. [Repository architecture and folder contracts](#os-02)
3. [Industry relevance, literature and claim workflow](#os-03)
4. [Dataset source, privacy, quality audit and data handling](#os-04)
5. [Preprocessing, encoding, feature engineering, split and leakage prevention](#os-05)
6. [Models, experiments and comparison](#os-06)
7. [Evaluation protocol and interpretation](#os-07)
8. [Explainability and industry application operating rules](#os-08)
9. [Writing, presentation, AI usage (<25%) and submission](#os-09)
10. [Version control, artifacts and reproducibility](#os-10)
11. [Roles, review and human decisions](#os-11)
12. [Daily research operations and milestone control](#os-12)
13. [Quality gates, risks and completion](#os-13)
14. [Template library and session forms](#os-14)
[Appendix A. Canonical definitions](#appendix-a)
[Appendix B. Registry catalog and minimum schemas](#appendix-b)
[Appendix C. Canonical stage map and dependency chain](#appendix-c)
[Appendix D. Metric and model-family reference](#appendix-d)
[Appendix E. Acronyms and glossary](#appendix-e)
[Appendix F. Source coverage and planning self-review](#appendix-f)
[Appendix G. Publication-readiness checklist](#appendix-g)

<a id="executive-summary"></a>
## Executive summary

This handbook establishes the end-to-end engineering, scientific, and governance rules for the team's Healthcare-domain Machine Learning project using `Dengue_Raw_Research_Data_v1.csv`. The step-by-step execution sequence, owner handoffs, and checklists live in the [50-step Execution Blueprint](./DENGUESENSE_PROJECT_EXECUTION_BLUEPRINT.md).

Direct read-only inspection of `Dengue_Raw_Research_Data_v1.csv` (SHA-256 `2fe2621d...c31`) confirms `1,018` rows and `23` columns (`22` predictors + `1` target `dengue_result`), encoded as UTF-8 with a byte-order mark (`utf-8-sig`), with `630` Dengue Positive (`61.89%`) and `388` Dengue Negative (`38.11%`) records. Unlike clean all-numeric benchmarks such as WDBC, this dataset is **mixed-type, bilingual (English + Bengali), and contains real-world data-quality defects** that must be explicitly governed before modeling:
- **Encoding & schema hazards:** UTF-8 BOM prefix on the first header (`\ufeffage` if read with plain `utf-8`); zero explicit patient/row ID column; `14` bilingual categorical columns containing mixed English and Bengali strings in parentheses.
- **Dirty numeric column (`max_temperature_f`):** Parsed as string because of `12` missing values (`NaN`), `1` misplaced city text entry (`'Munshiganj'`, row index `467`), and `1` physically implausible value (`'8'`, row index `264`).
- **Dirty high-cardinality geographic column (`district`):** `296` rows carry trailing whitespace (`'Dhaka '` vs `'Dhaka'`), inconsistent casing (`'gazipur'`), and spelling variants (`'Munsiganj'`, `'Chadpur'`, `'Kishorganj'`), inflating `18` canonical districts to `28` raw strings, with `Dhaka` representing `71.12%` (`724/1018`) of all records and `10` districts having `<= 4` rows.
- **Edge durations & minor ages:** `2` rows with `fever_days == 0`, `7` rows with `fever_days >= 15` (`15`–`16`), and `23` records with `age < 18` (`14`–`17` years), requiring provenance and ethical/privacy verification (`D04`).
- **Strong univariate symptom skews:** Early symptom indicators such as `early_fatigue` (`79.80%` positive when `Yes` vs `0.87%` when `No`), `early_appetite_loss` (`84.35%` vs `1.81%`), and `early_nausea` (`70.92%` vs `5.67%`), alongside inverse raw patterns for `early_abdominal_pain` (`40.27%` vs `73.97%`) and `early_diarrhea` (`51.40%` vs `72.01%`), demand explicit investigation of collection/recall bias and shortcut learning during EDA and XAI rather than blind acceptance of high benchmark scores.

Per the supplied project guideline (`Untitled document.pdf`), the project must demonstrate:
1. **Industry problem & practical application** in Healthcare (early dengue triage/screening support; intended users/stakeholders; measurable benefits; practical working system — not merely comparing accuracy tables).
2. **Dataset provenance & thorough EDA** (features, target balance, missingness, outliers, correlations, and distributions with visualizations).
3. **Leakage-safe preprocessing & feature engineering** (cleaning, bilingual normalization, encoding, scaling, domain feature engineering, train/test split).
4. **At least 8 ML models across at least 5 algorithm families**, including at least **1 ensemble model** and at least **1 neural-network-based model**.
5. **Hyperparameter tuning of at least 3 models** with before-and-after comparison on training-only CV.
6. **Comprehensive evaluation and explainability** (SHAP, LIME, or feature importance) justifying final model selection.
7. **Working application** (Streamlit, Gradio, Flask, FastAPI, or equivalent) demonstrating realistic industry input/output using the saved pipeline.
8. **AI Usage Policy (<25% substantive work)**, **17-section PDF report**, and **10-topic presentation** with all five members' full IDs on the title slide and in the footer of every slide.

All work begins `NOT STARTED` unless backed by saved `EXECUTION EVIDENCE`. Never fabricate dataset provenance, IRB approvals, literature metrics, model outputs, contribution records, or AI usage percentages.

## Authority and evidence labels

Use these labels consistently across trackers, decisions, code comments, and reports:

- **`COURSE REQUIREMENT`:** Explicitly mandated in `Untitled document.pdf` or latest instructor announcement. Cite the section/page.
- **`PLANNING RECOMMENDATION`:** Engineering or governance practice proposed in this Operating System to ensure leakage safety, reproducibility, and defensibility.
- **`SOURCE FACT`:** Directly verified by inspecting `Dengue_Raw_Research_Data_v1.csv`, official dataset documentation, or primary literature.
- **`OPEN DECISION`:** Unconfirmed team detail, deadline, provenance fact, or modeling choice. Must list owner, blocking step, and resolution evidence.
- **`EXECUTION EVIDENCE`:** A saved artifact or output tied to exact code commit, data hash, split manifest, and model ID.

Authority order: (1) latest instructor rubric and announcements; (2) `Untitled document.pdf`; (3) team-recorded decisions (`D01`–`D15`) within instructor rules; (4) this OS; (5) the Execution Blueprint; (6) code/library defaults. Note: `BREASTWISE_RESEARCH_OPERATING_SYSTEM.md`, `BREASTWISE_PROJECT_EXECUTION_BLUEPRINT.md`, and `ML Project Problem Statement (1).pdf` in the workspace belong to another team's Breast Cancer benchmark project and serve strictly as **structural planning references** — never copy their dataset claims, model constraints, member names, or deadlines into this project's report.

<a id="os-01"></a>
# 1. Project constitution, source authority and scope

## 1.1 Source-grounded facts ledger

Every rule and dataset observation below was directly verified from `Untitled document.pdf` (pp. 1–4) and read-only inspection of `Dengue_Raw_Research_Data_v1.csv` on `2026-12-01`:

| ID | Verified fact / requirement | Locator | Operating implication |
|---|---|---|---|
| `RF01` | Solution must be end-to-end and industry-oriented; training models and comparing accuracy alone does NOT satisfy the objective | `Untitled document.pdf` p. 1 (Sec. 1–2) | Frame Healthcare triage problem, stakeholders, measurable outcomes, and working app early |
| `RF02` | Must clearly explain industry problem/significance, intended users/stakeholders, proposed ML solution, expected benefits/outcomes, and practical application | `Untitled document.pdf` p. 1 (Sec. 2) | Embed stakeholder & workflow framing in `STEP-001`, Report Sec. 3 & 13, and Slides 2 & 8–9 |
| `RF03` | Dataset must have a clearly documented source; EDA must analyze features, target, missing values, outliers, correlations, and distributions with visualizations | `Untitled document.pdf` pp. 1–2 (Sec. 3.A) | Resolve dataset origin/IRB/license (`D04`) before finalizing report claims; audit all 23 fields |
| `RF04` | Preprocessing requires suitable cleaning, encoding, scaling, feature engineering, train/test split, and data-leakage prevention | `Untitled document.pdf` p. 2 (Sec. 3.B) | Build `ColumnTransformer` + `Pipeline` with fold-local cleaning, encoding, scaling, and FE |
| `RF05` | Must implement & compare `>= 8` ML models from `>= 5` algorithm families, including `>= 1` ensemble and `>= 1` neural-network model | `Untitled document.pdf` p. 2 (Sec. 3.C) | Register 8+ distinct estimators covering 6 families under one locked split/metric protocol |
| `RF06` | Must tune `>= 3` selected models and compare performance before and after optimization | `Untitled document.pdf` p. 2 (Sec. 3.D) | Run training-only stratified CV searches (`GridSearchCV`/`RandomizedSearchCV`) without touching test set |
| `RF07` | Must use suitable metrics, comparison tables, visualizations, and `>= 1` explainability method (SHAP, LIME, or feature importance) to justify final model | `Untitled document.pdf` p. 2 (Sec. 3.E) | Align positive-class metrics (`Dengue Positive`), map OHE features back cleanly, justify winner |
| `RF08` | Must build functional app (Streamlit, Gradio, Flask, FastAPI, or alternative) taking realistic inputs and giving meaningful outputs | `Untitled document.pdf` p. 2 (Sec. 3.F) | Serve frozen full pipeline in bilingual UI with input validation & non-diagnostic safety notice |
| `RF09` | AI-assisted work must remain strictly `< 25%` of substantive project work; students independently perform/validate core work; fabricated results/refs/contributions prohibited | `Untitled document.pdf` pp. 2–3 (Sec. 4) | Log all AI usage per artifact/member (`D12`); verify every generated line, citation, and table |
| `RF10` | PDF report requires exact **17 numbered sections** including Cover Page (title, course, group #, 5 members' names & IDs), `>= 3` Related Work refs, Contributions, AI Declaration | `Untitled document.pdf` p. 3 (Sec. 5) | Enforce 17-section report template (`STEP-046`) with machine-verified numbers and screenshots |
| `RF11` | Presentation requires **10 topics**, all 5 full IDs on title slide AND readable footer on **every slide**, all 5 members speak, live app demo, report consistency | `Untitled document.pdf` pp. 3–4 (Sec. 6) | Audit slide master footer, speaker allocation, and offline/fallback demo script in `STEP-047` |
| `RF12` | `Dengue_Raw_Research_Data_v1.csv` has SHA-256 `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`, `399,546` bytes, UTF-8 BOM (`\xef\xbb\xbf`), `1,018` rows × `23` columns | Direct CSV byte & Python audit (`2026-12-01`) | Read with `encoding='utf-8-sig'`; verify SHA-256 remains unchanged throughout pipeline |
| `RF13` | Target `dengue_result` has 0 nulls: `Dengue Positive (ডেঙ্গু পজিটিভ)` = `630` (`61.89%`), `Dengue Negative (ডেঙ্গু নেগেটিভ)` = `388` (`38.11%`) | Direct CSV audit (`2026-12-01`) | Positive class (`1`) is `Dengue Positive` (majority ~1.62:1); report sensitivity AND specificity |
| `RF14` | `max_temperature_f` contains `12` `NaN`s, `1` text value `'Munshiganj'` (row `467`), and `1` implausible numeric `'8'` (row `264`); `1,004` values span `99`–`107` °F | Direct CSV audit (`2026-12-01`) | Explicit cleaning rule (`D06`) + fold-local numeric imputation; never silently drop without audit |
| `RF15` | `district` has `296` trailing-space values, `'gazipur'` casing mismatch, and spelling variants (`Munsiganj`, `Chadpur`, `Kishorganj`); `Dhaka` = `724/1018` (`71.12%`); `10` districts have `<= 4` rows | Direct CSV audit (`2026-12-01`) | Deterministic string canonicalization + fold-local rare-category grouping inside `OneHotEncoder` |
| `RF16` | `fever_days` spans `0`–`16` (`2` zeros, `7` rows `>= 15`); `age` spans `14`–`71` (`23` rows `< 18`); `0` exact duplicate rows or feature vectors | Direct CSV audit (`2026-12-01`) | Verify minor-age (`14–17`) privacy/ethics compliance (`D04`) and `fever_days=0` biological validity |
| `RF17` | Strong univariate symptom gaps exist in raw file (`early_fatigue` `Yes` 79.80% vs `No` 0.87%; `early_appetite_loss` 84.35% vs 1.81%; `early_abdominal_pain` `Yes` 40.27% vs `No` 73.97%) | Direct CSV audit (`2026-12-01`) | Audit potential survey recall bias, sampling structure, and feature-dominance during EDA & XAI |

## 1.2 Industry alignment and binding course scope

**Selected industry domain:** **Healthcare** — Digital Early Dengue Screening & Outbreak-Aware Triage Support (`Untitled document.pdf` Sec. 2).

**Required industry exploration framing (must be verified and finalized in `STEP-001`):**
- **Industry problem and significance:** Dengue fever poses recurrent seasonal overload across Bangladesh healthcare facilities (particularly high-density urban hubs like Dhaka, Gazipur, and Narayanganj). Patients often present early with non-specific febrile symptoms (fever duration, headache, retro-orbital pain, myalgia/arthralgia, GI symptoms) before laboratory tests (NS1 antigen, IgM/IgG serology, CBC/platelet monitoring) are performed or returned, creating triage delays and misallocation of outpatient/ER resources.
- **Intended users and stakeholders:** Community health clinics, primary-care triage desks, telemedicine intake coordinators, digital health screening portals, and public health planners (as decision-support users), with patients as ultimate beneficiaries.
- **Proposed ML-based solution:** A leakage-safe, bilingual (English/Bengali) tabular ML pipeline ingesting 22 non-invasive early symptom, demographic, and environmental/exposure fields to generate a calibrated/thresholded screening probability, triage risk tier, and local feature-level explanation (e.g., SHAP/LIME waterfall) that explains *why* the model flagged a record.
- **Expected industry benefits and measurable outcomes:** Rapid pre-lab triage prioritization measured via high **Dengue-Positive Recall/Sensitivity** (minimizing missed probable dengue cases), balanced **Specificity** (limiting unnecessary panic/over-testing), high **ROC-AUC / PR-AUC** discrimination, sub-second local inference latency, and transparent human-readable symptom attributions.
- **Practical application:** An interactive web app (Streamlit/Gradio/FastAPI) featuring bilingual English/Bengali survey entry, strict input validation, risk categorization with warning-sign flags (e.g., early bleeding, severe vomiting/abdominal pain), and clear non-diagnostic guidance urging prompt clinical testing and physician evaluation.

**Binding course scope:**
- **Included:** Provenance/ethics verification (`D04`) and dataset audit of `Dengue_Raw_Research_Data_v1.csv`; descriptive EDA with `>= 4` visualization families; deterministic text/data cleaning; bilingual feature/target contract; stratified train/test holdout + training-only CV; leakage-safe mixed-type `ColumnTransformer` pipelines; domain feature engineering evaluated via CV ablation; `>= 8` classifiers across `>= 5` families (including ensembles and MLP); `>= 3` tuned models; single frozen held-out test evaluation; global & local XAI; functional bilingual app with parity/validation tests; 17-section PDF report; 10-topic presentation; <25% AI usage log; dated team contribution evidence.
- **Outside course scope:** Autonomous clinical diagnosis; claiming replacement of NS1/PCR/IgM testing or physician judgment; prescribing medication/fluid management; collecting or storing real identifiable patient records in the classroom demo; claiming nationwide generalization across rural Bangladesh when `71.12%` of data originates from Dhaka and no temporal/external cohort is present. A separate Q1/journal manuscript (`S08`) is strictly post-course and contingent on resolving data provenance, ethics/IRB status (especially for ages 14–17), and external/methodological novelty.

## 1.3 Candidate objectives and research questions

| Objective | Operational interpretation | Required evidence |
|---|---|---|
| `CO1` Industry framing & data audit | Document Healthcare dengue-triage problem, verify dataset provenance/IRB (`D04`), and quantify all quality/bilingual defects in `Dengue_Raw_Research_Data_v1.csv` | `docs/scope.md`, `docs/dataset_card.md`, `reports/data_quality_v1.md`, `01_eda.ipynb`, `>=4` figures |
| `CO2` Leakage-safe mixed-type prep & FE | Build reproducible UTF-8-sig ingestion, cleaning rules (`max_temperature_f`, `district`), encoding, scaling, and CV-validated domain feature engineering inside `Pipeline` | `docs/feature_contract.md`, `SPLIT001`, `src/preprocessing/`, FE ablation table, `G03` PASS |
| `CO3` Broad family benchmarking & tuning | Compare `>= 8` classifiers from `>= 5` families (incl. ensembles + NN) under identical protocol, and tune `>= 3` via training-only stratified CV | Model registry, `RUN####` logs, baseline & before/after tuning tables, `G04`/`G05` PASS |
| `CO4` Honest evaluation & XAI | Evaluate single frozen model once on untouched holdout; explain global/local drivers mapped back to original 22 features; check shortcut/survey bias | `EVAL` record, confusion matrix, ROC/PR curves, `XAI` artifacts, error & subgroup analysis |
| `CO5` Practical industry application | Deliver validated bilingual triage-support app loading exact serialized full pipeline with parity checks and mandatory medical disclaimer | `app/`, `app_test_matrix.md`, parity report, clean-run log, live demo screenshots |
| `CO6` Academic compliance | Produce 17-section report (`>=3` primary refs), 10-topic slides with full IDs on every footer, verified contributions, and `<25%` AI declaration | `reports/releases/`, contribution CSV, AI log, submission receipt, `G08` PASS |

**Primary course research question (`PLANNING RECOMMENDATION`):** *Under one leakage-controlled mixed-type preprocessing and stratified evaluation protocol on `Dengue_Raw_Research_Data_v1.csv`, how do eight classifiers across six algorithmic families compare in Dengue-Positive sensitivity, specificity, F1-score, and ROC-AUC; whether domain-engineered symptom composites improve CV generalization; and which early clinical and exposure features drive model predictions under SHAP/permutation explainability?*

## 1.4 Claims boundary, approved language and UI disclaimer

**Allowed wording (when evidenced):**
- "On the locked held-out benchmark split (`N = ...`), the tuned `<Model>` achieved Dengue-Positive recall of `X%` (`TP/(TP+FN)`) and specificity of `Y%` (`TN/(TN+FP)`)."
- "SHAP attributions indicate that within this fitted model and dataset, `early_fatigue` and `early_appetite_loss` exhibited the largest mean absolute contributions to positive predictions; these attributions reflect statistical associations in the collected dataset rather than causal biological mechanisms."
- "DengueSense AI demonstrates an educational early-screening and triage-prioritization workflow."

**Disallowed wording (prohibited in report, slides, and UI):**
- "Diagnoses dengue fever accurately for hospital deployment."
- "Replaces NS1 antigen, IgM/IgG, or CBC platelet testing."
- "Clinically validated across Bangladesh" (false: `71.12%` Dhaka concentration, single unverified dataset).
- "Proves that lack of appetite or fatigue causes dengue."

**Mandatory UI safety disclaimer (must appear on Home and Screening/Result screens before user interprets output):**
> **Non-Diagnostic Screening Notice:** DengueSense AI is an academic machine-learning decision-support prototype built for early symptom-based triage exploration. It is **not** a medical device and **cannot** diagnose, confirm, or rule out dengue infection. A "Negative" model output does not clear a febrile patient, and any warning signs (bleeding, persistent vomiting, severe abdominal pain) or persistent fever require immediate evaluation by a qualified physician and laboratory testing (e.g., NS1/CBC/IgM).

## 1.5 Open decisions ledger at initialization (`D01`–`D15`)

All entries below are **`OPEN DECISION`** at project start and block dependent downstream gates until resolved and logged in `docs/decisions.md`:

| ID | Decision / missing evidence | Owner | Resolve by | Required resolution |
|---|---|---|---|---|
| `D01` | Official title, Course (`Machine Learning`), Group `6`, and all 5 members' names & IDs recorded (`v1.1.0`); **remaining open:** exact course code/section, semester, and instructor name | `M1` + all 5 | `STEP-001` | Fill course code/instructor in `docs/scope.md` |
| `D02` | Role & peer-review allocation locked (`2026-12-01`) | All 5 (`M1` records) | `STEP-002` | Ratified `docs/responsibility_matrix.csv` |
| `D03` | Official deadlines (`11 Dec 2026`), report formatting/page rules, AI-percentage formula, hosted vs local demo requirement | `M1` with instructor | `STEP-003` | `docs/course_requirements.md` |
| `D04` | Mendeley Data v1 (`10.17632/t2h5528tc4.1`) provenance, self-reported survey label, minor-age (`14–17`, `n=23`) note | `M1` + `M2` review | `STEP-005` | Verified `docs/dataset_card.md` |
| `D05` | Stratified **`70 / 15 / 15`** Train / Validation / Test split (`712 / 153 / 153`, `random_state=42`) + `5-fold` training-only CV | `M2`/`M4` propose; user locked | `STEP-013` | Signed `docs/evaluation_protocol_v1.md` before modeling |
| `D06` | Exact cleaning rules for `max_temperature_f` (`12` `NaN`, `'Munshiganj'`, `'8'`), `fever_days` (`0`, `15–16`), `district` spelling variants (`Munsiganj` -> `Munshiganj`, `Chadpur` -> `Chandpur`, `Kishorganj` -> `Kishoreganj`), rare districts (`min_frequency` threshold), and class-balance weighting | `M1`/`M2` propose; `M4` reviews | `STEP-015` | Recorded `DEC` rules with before/after counts & sensitivity check |
| `D07` | Bilingual normalization contract & domain Feature Engineering candidates (raw-cleaned 22 features vs engineered composites tested via CV ablation) | `M2` + `M1`/`M4` | `STEP-016` | Frozen `docs/feature_contract.md` + ablation evidence |
| `D08` | Exact 8+ model lineup (e.g., LR, KNN, SVM, DT, RF, ET, GB or XGBoost/LightGBM, MLP), explicit baseline hyperparameters, and tuning search spaces/budgets (`>=3` models) | Model owners + `M4` | `STEP-019`/`028` | Versioned `src/configs/MODEL###.yaml` files |
| `D09` | XAI framework (`SHAP` Tree/Kernel/LinearExplainer + `PermutationImportance` + optional `LIME`), OHE-feature aggregation back to 22 original predictors, background sample size, local Positive/Negative case-selection rule | `M5` + `M2`/`M4` | `STEP-033` | Frozen `reports/explainability/XAI_PROTOCOL.md` |
| `D10` | Probability calibration assessment (Brier score / reliability curve) and decision threshold selection (default `0.50` vs training-CV OOF optimization for dengue sensitivity) | `M4`; team approves | `STEP-013`/`035` | Explicit protocol; never tune threshold on held-out test |
| `D11` | Report citation style (IEEE/APA), length/template, editable source (LaTeX/Word), and slide rehearsal schedule | `M1` with instructor | `STEP-003`/`046` | Documented submission checklist |
| `D12` | Operational calculation & tracking format for `< 25%` AI usage policy and member contribution verification | `M1` with instructor; all log | `STEP-003`/`004` | Honest `docs/ai_use.md` and `docs/contributions.csv` |
| `D13` | App framework (`Streamlit` vs `Gradio` vs `FastAPI`), English/Bengali bilingual toggle, sample-preset mode, and local vs cloud hosting | `M5` + `M1` | `STEP-037` | Approved app specification & fallback plan |
| `D14` | GitHub repository URL, branch strategy, visibility, and strict exclusion rules (confirming raw/processed dataset and any separate research manuscript stay excluded if restricted) | User/`M1` | `STEP-004` | Confirmed remote URL & `.gitignore` audit |
| `D15` | Post-course journal study feasibility (ethics/IRB clearance for minors, external multi-district validation, TRIPOD+AI/PROBAST+AI readiness) | All 5 + supervisor | After `STEP-047` | Signed `G09` go/no-go memo; independent of course grade |

<a id="os-02"></a>
# 2. Repository architecture and folder contracts

## 2.1 Canonical repository layout

Record any justified path departure in `docs/repository_map.md` before generating artifacts. Keep one canonical home per artifact type.

```text
DengueSense-AI/
  README.md
  requirements.txt                   # pinned dependencies + Python version lock
  .gitignore
  data/
    raw/
      Dengue_Raw_Research_Data_v1.csv  # READ-ONLY immutable raw bytes (SHA-256 tracked; Git-excluded if restricted by D04/D14)
    interim/                         # deterministic cleaned/normalized tables (reproducible via script)
    processed/                       # manifest-linked split artifacts (if permitted)
  notebooks/
    01_eda_audit.ipynb               # schema, quality audit, >=4 required charts, bounded observations
    02_feature_engineering_ablation.ipynb
    03_baselines.ipynb               # optional exploration; canonical runs execute via src/
    04_tuning_and_xai.ipynb
  src/
    data/                            # utf-8-sig loader, schema assertions, checksum verification
    preprocessing/                   # text normalization, ColumnTransformer, domain FE transformer, Pipeline factory
    models/                          # 8+ estimator configs & reproducible runner
    evaluation/                      # metrics, confusion matrices, ROC/PR curves, calibration & subgroup checks
    explainability/                  # SHAP / LIME / permutation wrappers & OHE aggregation
    inference/                       # shared hash-verified loader & prediction/explanation wrapper
    configs/                         # YAML configs for baselines & tuning grids
  app/
    app.py                           # Streamlit / Gradio / FastAPI application entry point
    validators.py                    # strict schema, range, and bilingual input checks
    tests/                           # A01-A14 parity & invalid-input test suite
    assets/                          # bilingual labels, non-diagnostic disclaimer copy
  models/
    registry/                        # model_registry.csv, model cards, SHA-256 hashes (weights stored per D14)
  reports/
    figures/                         # FIG01..FIG## generated solely from scripts/notebooks
    tables/                          # TAB01..TAB## machine-generated CSV/MD tables
    experiments/                     # RUN#### baseline & TUNE#### search logs
    evaluations/                     # EVAL### frozen test outputs & subgroup tables
    explainability/                  # XAI### global/local outputs & OHE mapping audit
    app_tests/                       # parity & validation logs + app screenshots
    releases/                        # COURSE_FINAL/ PDF report, slides, submission receipt
    publication/                     # strictly post-course S08 (excluded from public Git if required)
  docs/
    scope.md
    decisions.md
    responsibility_matrix.csv
    milestone_evidence.csv
    contributions.csv
    ai_use.md
    dataset_card.md
    feature_contract.md
    evaluation_protocol_v1.md
    repository_map.md
    course_requirements.md
```

## 2.2 Folder and root-file contracts

- `data/raw/` holds `Dengue_Raw_Research_Data_v1.csv` untouched. Never edit cells in Excel/pandas and overwrite this file.
- `src/` is the single source of truth for preprocessing, feature engineering, evaluation metrics, and inference. The app **must** import/call `src/inference/` and load the serialized full pipeline rather than copying preprocessing code.
- `requirements.txt` pins exact versions (`python`, `pandas`, `numpy`, `scikit-learn`, `shap`, `lime`, `matplotlib`, `seaborn`, `streamlit`/`gradio`, `joblib`, etc.) verified in a clean virtual environment.
- `.gitignore` must exclude local venvs, secrets, caches, temporary files, and — until `D04` & `D14` explicitly authorize sharing — `data/` and `reports/publication/`. Never apply a blanket `*.pdf` ignore that hides required course PDFs unless `D14` specifies otherwise, and always inspect `git status` before committing.

## 2.3 Privacy & data access tiers

1. **Public/team-shared source-controlled metadata:** `src/`, `app/`, `docs/`, aggregated plots/tables (`FIG##`/`TAB##`), model configs, run metadata without row-level data.
2. **Restricted until `D04` cleared:** Raw CSV bytes (`Dengue_Raw_Research_Data_v1.csv`), row-level split manifests, serialized weights if restricted, and individual prediction dumps. Note that `23` records belong to minors (`age` 14–17) and records carry `district` + `area_type`; even without names/phone numbers, treat raw rows conservatively until provenance and redistribution rights are confirmed in `STEP-005`.
3. **Never stored/logged:** Classroom app user inputs, uploaded batch CSV rows, IP addresses, or secrets.

<a id="os-03"></a>
# 3. Industry relevance, literature and claim workflow

## 3.1 Course-level literature expectation (`Untitled document.pdf` Sec. 5.4)

The PDF report mandates a **Related Work** section with **at least three relevant references**. Build a concise, source-verified literature matrix (`reports/literature/papers.csv`) covering:
1. **Dengue clinical triage & early symptom ML studies** (especially South/Southeast Asian or Bangladesh dengue cohorts using clinical/symptom predictors vs laboratory CBC/NS1 markers).
2. **Authoritative clinical dengue guidelines** (e.g., WHO Dengue guidelines for warning signs such as abdominal pain, persistent vomiting, mucosal bleeding — crucial for interpreting why `early_bleeding`, `vomiting_per_day`, and `early_abdominal_pain` behave as they do in our dataset!).
3. **Tabular ML benchmarking & XAI methodology** (e.g., tree ensembles vs neural networks on tabular clinical data; SHAP / Lundberg & Lee, LIME / Ribeiro et al., Scikit-learn / Pedregosa et al.).

Verify every DOI/URL and bibliographic detail directly against the primary source (`M1` leads search; `M4`/`M2` cross-check). Never cite unverified scores or hallucinated DOIs, and never compare our accuracy directly against papers using lab-test predictors (platelets, WBC, hematocrit, NS1) without stating the predictor-modality difference!

## 3.2 Claim-to-evidence rule

Every statement in the report, slides, or app must map to: `RF##` (source/file audit), `DEC###` (recorded decision), `RUN####` / `TUNE####` / `EVAL###` (machine-generated experiment output), `FIG##` / `TAB##` (script-generated artifact), or a verified literature citation (`P##`).

## 3.3 Post-course research gap workflow (`S08`, optional)

Only after `G08` course completion may the team evaluate a journal paper under `STEP-048`–`050`. Because `Dengue_Raw_Research_Data_v1.csv` lacks lab confirmations in the CSV schema, is heavily concentrated in Dhaka (`71.12%`), shows strong univariate symptom skews, and includes ages `14–17`, a credible journal submission would require verified IRB/ethical approval, transparent collection methodology, external/multi-center validation, calibration, and `TRIPOD+AI` + `PROBAST+AI` compliance.

<a id="os-04"></a>
# 4. Dataset source, privacy, quality audit and data handling

## 4.1 Verified baseline inventory of `Dengue_Raw_Research_Data_v1.csv`

Direct read-only inspection on `2026-12-01` established the following **`SOURCE FACT`** baseline (to be completed with origin, collection period, diagnostic gold standard used for `dengue_result`, ethics/IRB, and license terms in `docs/dataset_card.md` under `D04`):

- **File identity:** `Dengue_Raw_Research_Data_v1.csv`, `399,546` bytes, SHA-256 `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`, UTF-8 with BOM (`\xef\xbb\xbf`).
- **Dimensions:** `1,018` rows × `23` columns (`22` candidate predictors, `1` binary target `dengue_result`, `0` ID columns).
- **Duplicate check:** `0` exact duplicate rows and `0` duplicate 22-feature vectors (both raw and after whitespace stripping).

| # | Column name | Raw dtype | Nulls | Domain / Observed values & anomalies | Planned role / type |
|---|---|---|---|---|---|
| 1 | `age` | `int64` | `0` | `14`–`71` yrs (mean `34.12`, SD `11.09`, median `33`); `23` rows `< 18` yrs (`14–17`) | Numeric predictor |
| 2 | `gender` | `str` | `0` | `'Male (পুরুষ)'` (`767`, `75.34%`), `'Female (মহিলা)'` (`251`, `24.66%`) | Binary categorical |
| 3 | `district` | `str` | `0` | `28` raw strings (`296` trailing-space values; `'gazipur'` case mismatch; `'Munsiganj'`, `'Chadpur'`, `'Kishorganj'`). Canonical ~`18` districts; `Dhaka` = `724` (`71.12%`), `Gazipur` = `108`, `Narayanganj` = `76`, `Faridpur` = `38`, `Madaripur` = `20`, `Munshiganj` = `20`, `Manikganj` = `11`, `Shariatpur` = `7`, `10` districts `<= 4` rows | High-cardinality categorical (clean + fold-safe rare grouping) |
| 4 | `area_type` | `str` | `0` | Urban/City Corp (`837`), Semi-urban/Municipality (`96`), Rural/Village (`85`) | 3-level categorical |
| 5 | `ever_dengue` | `str` | `0` | `'No (না)'` (`954`), `'Yes (হ্যাঁ)'` (`64`) | Binary categorical |
| 6 | `household_dengue_exposure_14d` | `str` | `0` | `'No (না)'` (`764`), `'Yes (হ্যাঁ)'` (`247`), `'Not sure (নিশ্চিত নই)'` (`7`) | 3-level categorical |
| 7 | `stagnant_water` | `str` | `0` | `'Yes (হ্যাঁ)'` (`747`), `'No (না)'` (`173`), `'Not sure (নিশ্চিত নই)'` (`98`) | 3-level categorical |
| 8 | `fever_days` | `int64` | `0` | `0`–`16` days (mean `6.56`, SD `2.33`, median `6`); `2` rows = `0`, `6` rows = `15`, `1` row = `16` | Numeric predictor |
| 9 | `max_temperature_f` | `str` | `12` | **Dirty numeric:** `12` `NaN`, `'Munshiganj'` (`1`, row `467`), `'8'` (`1`, row `264`); `1,004` valid `99`–`107` °F (mode `104`) | Numeric (after invalid->`NaN` & fold-local impute) |
| 10 | `headache_severity` | `int64` | `0` | `0`–`10` scale (value `1` absent; mean `8.51`, median `9`) | Ordinal/numeric predictor |
| 11 | `retro_orbital_pain` | `int64` | `0` | `0`–`10` scale (mean `4.25`, median `5`) | Ordinal/numeric predictor |
| 12 | `muscle_pain` | `int64` | `0` | `0`–`10` scale (values `1, 2` absent; mean `7.44`, median `8`) | Ordinal/numeric predictor |
| 13 | `joint_pain` | `int64` | `0` | `0`–`10` scale (mean `6.89`, median `8`) | Ordinal/numeric predictor |
| 14 | `vomiting_per_day` | `int64` | `0` | `0`–`6` count/day (mean `1.98`, median `2`) | Numeric/count predictor |
| 15 | `early_nausea` | `str` | `0` | `'Yes (হ্যাঁ)'` (`877`), `'No (না)'` (`141`) | Binary categorical |
| 16 | `early_rash` | `str` | `0` | `'No (না)'` (`794`), `'Yes (হ্যাঁ)'` (`224`) | Binary categorical |
| 17 | `early_bleeding` | `str` | `0` | `'No (না)'` (`962`), `'Yes (হ্যাঁ)'` (`56`) | Binary categorical |
| 18 | `early_abdominal_pain` | `str` | `0` | `'No (না)'` (`653`), `'Yes (হ্যাঁ)'` (`365`) | Binary categorical |
| 19 | `early_fatigue` | `str` | `0` | `'Yes (হ্যাঁ)'` (`787`), `'No (না)'` (`231`) | Binary categorical |
| 20 | `early_appetite_loss` | `str` | `0` | `'Yes (হ্যাঁ)'` (`741`), `'No (না)'` (`277`) | Binary categorical |
| 21 | `early_chills` | `str` | `0` | `'Yes (হ্যাঁ)'` (`568`), `'No (না)'` (`450`) | Binary categorical |
| 22 | `early_diarrhea` | `str` | `0` | `'No (না)'` (`518`), `'Yes (হ্যাঁ)'` (`500`) | Binary categorical |
| 23 | `dengue_result` | `str` | `0` | `'Dengue Positive (ডেঙ্গু পজিটিভ)'` (`630`, `61.89%`), `'Dengue Negative (ডেঙ্গু নেগেটিভ)'` (`388`, `38.11%`) | **Target** (`1` = Positive, `0` = Negative) |

## 4.2 Immutable raw bytes and derived releases

`Dengue_Raw_Research_Data_v1.csv` is designated **`DS001`** and remains strictly read-only. Every intake script (`src/data/load_dengue.py`) must verify the SHA-256 checksum, read using `encoding='utf-8-sig'`, assert exact column names/order, and fail loudly if raw columns or target categories change. Derived tables receive release IDs (`REL001`, etc.) tracing back to `DS001` hash + code commit.

## 4.3 Quality audit and explicit cleaning rules (`D06`)

All quality responses follow five disciplined classes:
1. **Deterministic stateless formatting fixes (safe pre-split or inside stateless step):**
   - Strip UTF-8 BOM via `utf-8-sig`.
   - Trim leading/trailing whitespace across all string columns (resolves `296` trailing-space `district` anomalies).
   - Apply documented title-casing and spelling dictionary to `district` (`'gazipur'` -> `'Gazipur'`, `'Munsiganj'` -> `'Munshiganj'`, plus confirm `'Chadpur'` -> `'Chandpur'` and `'Kishorganj'` -> `'Kishoreganj'` in `D06`).
   - Coerce invalid `max_temperature_f` entries (`'Munshiganj'` at row `467`, and out-of-range `'8'` at row `264` via explicit biological bounds e.g. `[95.0, 108.0]` °F) to `NaN` rather than silently deleting rows (because deleting `14` rows alters dataset prevalence — `10` of those `14` bad-temp rows are `Dengue Negative`!).
2. **Learned imputation (strictly inside CV training folds):**
   - Impute the `14` resulting `NaN` values in `max_temperature_f` inside the training Pipeline (`SimpleImputer(strategy='median')` with optional `add_indicator=True` evaluated via CV).
3. **Retain-with-audit vs exclusion sensitivity:**
   - Retain the `2` `fever_days == 0` rows (`73`, `311`) and `7` `fever_days >= 15` rows (`15–16` days) by default (do not drop outliers solely for extremeness), and run a documented **sensitivity check** on training CV to verify model stability with/without `fever_days == 0` and with/without the `14` invalid-temp rows (`D06`).

## 4.4 Privacy, minor participants, and survey-bias disclosure

- Verify under `D04` how `Dengue_Raw_Research_Data_v1.csv` was collected (consent, anonymization, and whether `23` adolescent records `age 14–17` carry guardian/institutional permission).
- Verify what `dengue_result` represents (lab-confirmed NS1/IgM/PCR vs physician diagnosis vs self-reported diagnosis). If unknown, explicitly document it as a primary dataset limitation!
- Document potential **survey/recall bias**: `early_fatigue` (`No` -> only `2/231` positive) and `early_appetite_loss` (`No` -> only `5/277` positive) exhibit extreme separation, whereas `early_abdominal_pain` and `early_diarrhea` correlate negatively with positivity in this dataset. Treat these as dataset-specific statistical patterns, never universal clinical rules.

<a id="os-05"></a>
# 5. Preprocessing, encoding, feature engineering, split and leakage prevention

## 5.1 Target and bilingual feature contract (`docs/feature_contract.md`)

Lock one versioned feature contract before any model run (`STEP-012`):
- **Prediction unit:** One survey/clinical screening record matching the 22 predictor fields.
- **Target encoding:** `Dengue Positive (ডেঙ্গু পজিটিভ)` -> `1` (positive class); `Dengue Negative (ডেঙ্গু নেগেটিভ)` -> `0` (negative class). Assert exact string set of size `2`.
- **Bilingual canonicalization:** Every categorical predictor has canonical English-plus-Bengali labels (or mapped English keys in the inference wrapper, aligned via an explicit lookup dictionary so neither scripts nor the bilingual UI can invert `'Yes (হ্যাঁ)'` / `'No (না)'`).
- **No ID predictor:** `Dengue_Raw_Research_Data_v1.csv` has no ID column; assign deterministic row IDs (`ROW_0000`..`ROW_1017` + row SHA-256) strictly for split tracking and audit, never as model inputs.

## 5.2 Split protocol (`D05`)

- **Three-way stratified partition (`70 / 15 / 15`):** One fixed stratified split (`70%` train `n=712`, `15%` validation `n=153`, `15%` held-out test `n=153`, `random_state=42`, finalized in `D05`). Verify class balance (~`61.89%` positive) matches across all three partitions.
- **Cross-validation & validation split role:** Stratified `5-fold` CV strictly inside the `712`-row `train` partition for baseline stability checks, feature-engineering ablation, and hyperparameter tuning; the `153`-row `validation` split serves as the independent development validation set for comparing tuned candidates, assessing probability calibration, locking the operating threshold, and selecting local XAI examples.
- **Zero-overlap manifest:** Save `reports/splits/SPLIT001.csv` with original row index, SHA-256 of normalized row values, target, and partition (`train`/`val`/`test`). Keep `test` (`n=153`) strictly locked until candidate freeze (`G06`).

## 5.3 Model-specific leakage-safe `ColumnTransformer` & `Pipeline` boundaries

All learned preprocessing steps reside inside Scikit-learn `Pipeline` / `ColumnTransformer` objects fit **exclusively inside each training fold**:

| Feature group (count) | Stateless normalization | Fold-local learned transform (`Scale-Sensitive`: LR, KNN, SVM, MLP) | Fold-local learned transform (`Tree/Ensemble`: DT, RF, ET, GB/XGB) |
|---|---|---|---|
| Numeric (`8`: `age`, `fever_days`, `max_temperature_f`, `headache_severity`, `retro_orbital_pain`, `muscle_pain`, `joint_pain`, `vomiting_per_day`) | Invalid `max_temperature_f` (`'Munshiganj'`, `'8'`) -> `NaN` | `SimpleImputer(strategy='median', add_indicator=...)` -> `StandardScaler()` (or `RobustScaler` tested via CV) | `SimpleImputer(strategy='median', add_indicator=...)` (unscaled; preserve interpretability) |
| Binary categorical (`10`: `gender`, `ever_dengue`, 8 `early_*` symptoms) | Strip whitespace & map via explicit dict (`Male=1/Female=0`, `Yes=1/No=0`) | Passed cleanly as `0/1` numeric (optionally scaled if uniform scaling used; track for XAI) | Passed directly as `0/1` |
| 3-level categorical (`3`: `area_type`, `household_dengue_exposure_14d`, `stagnant_water`) | Strip whitespace; preserve `'Not sure (নিশ্চিত নই)'` as distinct level | `OneHotEncoder(handle_unknown='ignore', drop=None)` (consider `drop='if_binary'` or full OHE for SHAP clarity; keep consistent!) | `OneHotEncoder(handle_unknown='ignore')` |
| High-cardinality geographic (`1`: `district`) | Strip + title + spelling fix (`Munsiganj`->`Munshiganj`, etc.) | `OneHotEncoder(min_frequency=..., handle_unknown='infrequent_if_exist')` inside fold (groups rare districts `<= 4` rows safely without leaking test frequencies!) | Same fold-local `OneHotEncoder(min_frequency=...)` (or CV ablation comparing with vs without `district`) |

## 5.4 Domain-grounded Feature Engineering (`Untitled document.pdf` Sec. 3.B)

Feature engineering is an explicit requirement in `Untitled document.pdf`. Construct a **stateless, row-wise Scikit-learn custom transformer** (zero leakage because every calculation uses only values within the single record!) implementing clinically grounded features, and evaluate **Set A (22 baseline predictors)** vs **Set B (22 + engineered features)** inside training CV before freezing (`D07`):
- `pain_severity_index`: Mean or sum of `headache_severity`, `retro_orbital_pain`, `muscle_pain`, and `joint_pain` (captures classic dengue "breakbone fever" multi-site pain burden).
- `early_symptom_count`: Count of positive `early_*` symptoms (`0`–`8` across nausea, rash, bleeding, abdominal pain, fatigue, appetite loss, chills, diarrhea).
- `warning_sign_flag`: Binary clinical triage flag indicating presence of WHO-aligned warning features (`early_bleeding == Yes` OR `early_abdominal_pain == Yes` OR `vomiting_per_day >= 3`).
- `high_fever_flag` / `fever_intensity`: Indicator for `max_temperature_f >= 103.0` °F (computed safely after fold-local imputation, or `temp_missing_flag` tracking missing/corrupted temperature).
- `exposure_risk_score`: Combined environmental/household exposure indicator (`household_dengue_exposure_14d == Yes` + `stagnant_water == Yes`).

**Rule:** Never engineer target-encoded features outside CV folds, never compute global means/quantiles across the full dataset, and retain engineered features in the frozen pipeline **only** if training CV ablation proves equal or improved generalization without hurting explainability or introducing instability.

## 5.5 Leakage audit checklist (`G03`)

Before `G03` passes, an independent reviewer (`M4`) verifies: (1) stratified split precedes all imputation, scaling, rare-category `min_frequency` OHE, and feature selection; (2) no global `.fit()` or `.fit_transform()` runs before CV; (3) `district` spelling canonicalization uses a deterministic dictionary rather than dataset-wide target statistics; (4) SMOTE/resampling (if explored in `D06`) stays strictly inside training folds via `imblearn.pipeline.Pipeline` — never on validation/test folds; (5) all 8+ models consume the exact same `SPLIT001` indices and `feature_contract.md` schema.

<a id="os-06"></a>
# 6. Models, experiments and comparison

## 6.1 Required model catalog (`Untitled document.pdf` Sec. 3.C)

The course specifies `>= 8` models, `>= 5` algorithm families, `>= 1` ensemble, and `>= 1` neural network. Recommended baseline lineup (covering **6 distinct families**, `3+` ensembles, and `1` neural network — finalize exact boosting/optional models under `D08`):

| # | Estimator | Algorithm family | Preprocessing branch | Provisional owner (`D02`) |
|---|---|---|---|---|
| 1 | **Logistic Regression** | Linear / Statistical | Numeric imputed + scaled; OHE categoricals | `M2` |
| 2 | **K-Nearest Neighbors (KNN)** | Distance-based | Numeric imputed + scaled; OHE categoricals | `M2` |
| 3 | **Support Vector Machine (SVM)** | Kernel-based | Numeric imputed + scaled; OHE categoricals | `M2` |
| 4 | **Decision Tree Classifier** | Tree-based (single) | Numeric imputed (unscaled); OHE categoricals | `M3` |
| 5 | **Random Forest Classifier** | Ensemble — Bagging | Numeric imputed (unscaled); OHE categoricals | `M3` |
| 6 | **Extra Trees Classifier** | Ensemble — Randomized Trees | Numeric imputed (unscaled); OHE categoricals | `M3` |
| 7 | **Gradient Boosting** *(or XGBoost / LightGBM / HistGB — finalize in D08)* | Ensemble — Boosting | Numeric imputed (unscaled); OHE categoricals | `M3` |
| 8 | **MLP Classifier** *(Neural Network)* | Neural Network | Numeric imputed + scaled; OHE categoricals | `M5` |
| *(Optional 9–10)* | *XGBoost / LightGBM / Naive Bayes* | *Boosting / Probabilistic* | *Same shared protocol* | *Assigned in `D08`* |

Note: If `XGBoost` or `LightGBM` is included in addition to or in place of `GradientBoostingClassifier`, record exact package version (`requirements.txt`), explicit missing-value handling, and confirm SHAP compatibility (`TreeExplainer`).

## 6.2 Experiment identity and baseline protocol

Every training run gets an immutable `RUN####` ID logging: `DS001` hash, `SPLIT001` hash, `feature_contract` version, `FE` flag (`Set A` vs `Set B`), code commit, Python/sklearn versions, explicit hyperparameters (no hidden defaults), seeds, CV fold metrics (mean ± SD across folds), convergence/runtime warnings, and failed runs. Never overwrite or delete failed runs.

## 6.3 Hyperparameter tuning (`Untitled document.pdf` Sec. 3.D)

Tune **at least 3 selected models** (e.g., **SVM**, **Random Forest**, and **Gradient Boosting / XGBoost** or **MLP Classifier** — selected from distinct families based on training CV performance & computational feasibility, never test score). Before executing any search (`STEP-028`), freeze: search space bounds, `GridSearchCV`/`RandomizedSearchCV` iteration count, inner/outer CV splitter, primary refit metric (e.g., `roc_auc` or `f1` / recall-constrained `roc_auc` per `D05`), and tie-breaking policy. Produce exact **before vs after optimization** CV tables.

## 6.4 Model comparison and selection freeze (`G06`)

Compare all baseline and tuned candidates strictly on `train` CV (`n=712`) and `validation` (`n=153`) estimates (mean ± SD + validation split). Weigh:
- **Dengue-Positive Recall/Sensitivity** (cost of missed positive cases in early screening);
- **Specificity & Precision** (avoiding excessive false alarms in negative febrile patients);
- **ROC-AUC & PR-AUC** (threshold-free discrimination);
- **Calibration / stability across folds / interpretability** (XAI reliability).
Freeze the single selected pipeline, config hash, and threshold policy (`G06`) **before** evaluating the untouched `15%` (`n=153`) held-out test set.

<a id="os-07"></a>
# 7. Evaluation protocol and interpretation

## 7.1 Required metrics and conventions

Define **`1 = Dengue Positive (ডেঙ্গু পজিটিভ)`** as the positive class and **`0 = Dengue Negative (ডেঙ্গু নেগেটিভ)`** as the negative class:
- **Accuracy:** `(TP + TN) / (TP + TN + FP + FN)` — state baseline prevalence (`61.89%` positive) so naive majority-class accuracy is explicit.
- **Dengue-Positive Precision:** `TP / (TP + FP)`.
- **Dengue-Positive Recall / Sensitivity:** `TP / (TP + FN)` — report raw `FN` count and denominator explicitly.
- **Specificity (Dengue-Negative Recall):** `TN / (TN + FP)` — report raw `FP` count and denominator explicitly.
- **F1-Score:** Positive-class `F1 = 2 * P * R / (P + R)` (plus Macro-F1 clearly labeled in a separate column so averaging never blurs class performance).
- **ROC-AUC & PR-AUC:** Computed strictly from continuous positive-class probabilities/decision scores (`predict_proba[:, 1]` or `decision_function`), never hard `0/1` predictions.
- **Calibration check (`D10`):** Report Brier score and a reliability/calibration curve on training OOF (and final held-out test once frozen) so users know whether predicted probabilities are well-calibrated or uncalibrated model scores.

## 7.2 Threshold policy (`D10`)

Lock threshold rule prior to final test: either default `0.50` OR a training-CV out-of-fold (OOF) operating threshold chosen to target a clinically sensible screening recall floor (e.g., maximizing Youden's $J$ or achieving `Recall >= 0.90` subject to minimum Specificity). **Never** adjust the classification threshold after viewing held-out test results.

## 7.3 Held-out evaluation, subgroup checks & error analysis

Execute the frozen pipeline on the `15%` (`n=153`) test partition **once** (`STEP-044`). Alongside aggregate metrics, report descriptive **subgroup breakdowns** (subject to sample-size caveats!) across:
- `gender` (Male vs Female);
- `district` (`Dhaka` vs non-Dhaka districts);
- `area_type` (Urban vs Semi-urban/Rural);
- Clean vs imputed `max_temperature_f` records.
Inspect False Negatives (missed dengue positives) and False Positives (false alarms) to understand model failure modes (e.g., atypical presentations lacking `early_fatigue` or `early_appetite_loss`) without modifying the frozen model afterward.

<a id="os-08"></a>
# 8. Explainability and industry application operating rules

## 8.1 Explainability protocol (`Untitled document.pdf` Sec. 3.E)

Produce both **global** and **local** explanations on the selected candidate model (`XAI###`):
- **Methods:** Primary **SHAP** (`TreeExplainer` for tree ensembles / `LinearExplainer` for LR / `KernelExplainer` with small training k-means/stratified background for SVM/MLP/KNN) cross-checked with **Permutation Feature Importance** on training CV folds (and optional **LIME** tabular local examples).
- **Critical mixed-type requirement:** Because `OneHotEncoder` expands `area_type`, `household_dengue_exposure_14d`, `stagnant_water`, and `district` into multiple dummy columns, the XAI wrapper **must** map `ColumnTransformer.get_feature_names_out()` cleanly and sum/aggregate SHAP values back to the **original 22 predictor concepts** (plus any engineered features) so clinicians/evaluators see interpretable feature rankings rather than raw `cat__district_Dhaka` fragments alone.
- **Bias & shortcut audit:** Explicitly examine whether the model relies disproportionately on `early_fatigue`, `early_appetite_loss`, and `early_nausea` (reflecting the raw dataset's sharp univariate separation), and check what happens to predictions when only fever + pain symptoms are entered.
- **Case selection rule:** Pick local explanation examples (e.g., 1 True Positive, 1 True Negative, and 1 illustrative False Negative or borderline case) using a deterministic rule prior to cherry-picking.

## 8.2 Industry-oriented application (`Untitled document.pdf` Sec. 3.F)

- **Stack (`D13`):** **Streamlit** (recommended for rapid multi-page data/XAI visualization) or **Gradio / FastAPI + HTML** — confirm with team/instructor in `STEP-037`.
- **Mandatory bilingual UX:** Because `Dengue_Raw_Research_Data_v1.csv` uses English + Bengali survey fields, provide clean English + Bengali labels in the input form (mapped internally via the exact `feature_contract.md` canonical strings) so real local community triage workers or Bangladeshi users can operate it effortlessly.
- **Required views:**
  1. **Home / Safety Brief:** Industry context, intended triage role, prominent non-diagnostic disclaimer (`Sec. 1.4`).
  2. **Early Triage Screening (Predict):** Validated 22-field form + optional permitted demo presets (e.g., Sample Classic Febrile Case, Sample Low-Symptom Case — clearly synthetic/public, never real patient PII) + optional schema-checked CSV batch screen (processed strictly in memory, never saved).
  3. **Screening Result & Explanation:** Predicted class (`Dengue Positive Flag` / `Dengue Negative Flag` labeled as screening indicator, not diagnosis), continuous model score + threshold context, **WHO-aligned symptom warning banner** if `early_bleeding`, severe vomiting, or persistent high fever is entered, and **local SHAP/LIME waterfall explanation** showing top contributing factors for that record.
  4. **Model Comparison & Performance:** Verified baseline, tuned, and final frozen held-out metrics, confusion matrix, ROC/PR curves linked directly to `EVAL###` JSON/CSV (never hardcoded manually before `STEP-044`!).
  5. **Dataset, Fairness & Limitations:** Summary of `Dengue_Raw_Research_Data_v1.csv`, Dhaka geographic skew (`71.12%`), data quality disclosures, and clear clinical limitations.

## 8.3 Input validation & parity contract

The app **must**:
- Load the exact serialized full `Pipeline` (preprocessing + feature engineering + estimator) via `src/inference/` and verify its **SHA-256 hash** on startup; fail closed if missing or mismatched.
- Enforce strict biological and schema bounds in `app/validators.py` (e.g., reject non-numeric temperature like `'Munshiganj'`, reject out-of-range temperature `< 95` or `> 108` °F like `'8'`, trim whitespace on district strings, map unknown districts cleanly to `"Other / Infrequent"`, validate pain scores `0`–`10` and `age` bounds).
- Pass a **100% pipeline parity test** (`STEP-042`): identical inputs sent to the raw serialized `.joblib` pipeline in Python and through the live app UI/API must return identical predicted labels and probabilities within `1e-9` floating-point tolerance.

<a id="os-09"></a>
# 9. Writing, presentation, AI usage (<25%) and submission

## 9.1 Mandatory 17-section PDF report structure (`Untitled document.pdf` Sec. 5)

Follow the exact numbered sequence from `Untitled document.pdf` p. 3:

1. **Cover Page:** Project title, course details, group number, and all five members' full names and student IDs.
2. **Abstract.**
3. **Industry Background and Problem Statement** (explicitly covering all 5 Sec. 2 industry points).
4. **Related Work** — At least **three** verified relevant references.
5. **Proposed Solution and System Architecture** (end-to-end pipeline + inference/app diagram).
6. **Dataset Description** (provenance, SHA-256, 1,018 × 23 schema, bilingual labels, limitations).
7. **Exploratory Data Analysis** (target distribution, missingness, anomalies, correlations, class-split plots, bounded observations).
8. **Data Preprocessing and Feature Engineering** (UTF-8-sig handling, cleaning `DEC` rules, bilingual encoding, fold-local scaling/OHE/rare-district grouping, domain FE + CV ablation, leakage prevention).
9. **Model Development and Experimental Setup** (`>=8` models, `>=5` families, ensemble + NN, locked split, CV design, baseline configs).
10. **Hyperparameter Tuning** (`>=3` tuned models, search spaces, training-CV before/after comparison).
11. **Experimental Results and Model Comparison** (common metrics, confusion matrices, ROC/PR curves, calibration/subgroup/error analysis).
12. **Explainability and Interpretation** (global + local SHAP/LIME/permutation importance, OHE aggregation, survey-bias caveats).
13. **Working Application and Industry Relevance** (UI architecture, bilingual input validation, live screenshots, parity checks, triage value).
14. **Discussion, Limitations, and Future Work** (Dhaka `71.12%` skew, symptom-only vs lab tests, minor ages `14–17` ethics, calibration/external validation roadmap).
15. **Individual Team Member Contributions** (dated, verified matrix signed by all 5 members).
16. **AI Usage Declaration** (tools, purposes, affected sections, estimated assistance percentage strictly `< 25%`).
17. **References** (verified primary links/DOIs, matching in-text citations).

## 9.2 Mandatory 10-topic presentation & slide rules (`Untitled document.pdf` Sec. 6)

Cover all **10 required topics**: (1) Title, industry & 5 members' names/IDs; (2) Industry problem, objectives & proposed solution; (3) Dataset, EDA & preprocessing; (4) Feature engineering & model development; (5) Hyperparameter optimization; (6) Model comparison & evaluation; (7) Explainability & interpretation; (8) Working application demonstration; (9) Industry benefits & limitations; (10) Individual contributions & AI usage declaration.

**Non-negotiable presentation compliance checks (`Untitled document.pdf` p. 4):**
- All **five students' full IDs** appear on the **title slide** AND in a **readable footer on EVERY slide**.
- **Every member speaks** and explains their assigned technical work.
- **Live demonstration** of the working ML application during the presentation (with pre-tested local backup + screenshots if network/cloud fails).
- **100% numeric consistency** between slides, app Performance tab, and submitted PDF report.
- Note: Per `Untitled document.pdf` p. 4, slides are prepared for in-class presentation and do not need to be submitted unless instructor (`D03`) overrides.

## 9.3 AI usage policy (< 25%) & honesty mandate (`Untitled document.pdf` Sec. 4)

- AI assistance **must remain strictly below 25% of substantive project work**.
- Every member logs AI tool usage per task/artifact in `docs/ai_use.md` (tool, prompt scope, affected artifact, human verification/rewrite performed, estimated effort share), and confirms how they personally ran, debugged, and understood the code/analysis.
- Confirm with the instructor (`D03`/`D12`) how `< 25%` is measured (substantive engineering/analysis hours vs report text vs code); never fabricate an arbitrary percentage without supporting log entries.
- **Zero fabrication:** Never invent results, citations, screenshots, or member contributions.

<a id="os-10"></a>
# 10. Version control, artifacts and reproducibility

- **Git conventions:** Feature branches (`feat/eda`, `feat/preprocessing`, `feat/models`, `feat/app`), pull-request/peer review before modifying `src/preprocessing/`, `SPLIT001`, or `src/evaluation/`. Never rewrite history to hide mistakes or test exposure.
- **Git exclusions (`D14`):** Inspect `git status` and `.gitignore` before every commit/push. Keep `Dengue_Raw_Research_Data_v1.csv` (and row-level data/models if restricted by `D04`) plus `reports/publication/` out of public Git unless explicitly cleared.
- **Reproducibility manifest:** Every `RUN####`/`EVAL###` saves exact code commit hash, `DS001` SHA-256, `SPLIT001` SHA-256, `feature_contract` version, Python/package versions (`requirements.txt`), and random seeds.
- **Model artifact card:** Serialized `.joblib` stores pipeline hash, Scikit-learn version, exact 22 raw feature names/order, target mapping (`0=Negative, 1=Positive`), threshold value, and training `RUN` / `EVAL` lineage.

<a id="os-11"></a>
# 11. Roles, review and human decisions

## 11.1 Group 6 5-member roster and proposed roles (`D02` pending confirmation)

`Untitled document.pdf` requires a 5-member team where **every member implements, explains, and presents substantive work**. Names and IDs below are transcribed from Group 6's registration table (`2026-12-01`); exact role allocation (`D02`) is finalized by team agreement in `STEP-002`:

| Slot | Student Name & ID (Verified) | Primary ownership (`D02` proposal) | Independent review duty | Report & slide ownership |
|---|---|---|---|---|
| `M1` | **Rakib Mondol** (`232-15-146`) | Project coordination, industry framing, dataset provenance (`D04`), EDA notebook & quality audit, report editorial merge | Verify citations, contribution logs, slide footer IDs, and `<25%` AI log | Cover, Abstract, Industry Background, Related Work, Dataset/EDA, Limitations, Contributions/AI |
| `M2` | **Jahidul Islam** (`232-15-258`) | `utf-8-sig` intake, cleaning `DEC` rules, bilingual `feature_contract.md`, `SPLIT001`, `ColumnTransformer` + domain FE, **LR / KNN / SVM** baselines | Audit model evaluation scripts & XAI OHE feature mapping | Preprocessing & Feature Engineering, Leakage control, LR/KNN/SVM methods |
| `M3` | **Sumaiya Islam Trisha** (`232-15-700`) | Tree & Ensemble suite (**Decision Tree, Random Forest, Extra Trees, Gradient Boosting / XGBoost**) + ensemble tuning execution | Audit `M2` pipeline configs & `M5` MLP convergence logs | System Architecture, Tree/Ensemble model descriptions & tuning |
| `M4` | **Sanzida Akter Nupur** (`232-15-759`) | Common run interface, metric unit-check, hyperparameter tuning orchestration (`>=3` models), calibration/thresholding, frozen held-out test (`EVAL`), error/subgroup analysis | Audit `G03` leakage boundaries, positive class order, and test isolation (`G06`) | Experimental Setup, Tuning tables, Results/Comparison, Error analysis |
| `M5` | **Abdur Rahman Nayeem** (`232-15-143`) | **MLP Classifier** (Neural Network) + tuning, **SHAP/LIME** explainability wrapper + OHE aggregation, **Bilingual App** (`app/`), input validator & parity tests | Clean-clone install test, UI safety disclaimer audit, live demo backup | Neural Net setup, Explainability & Interpretation, Working Application & Demo |

Notice how this balanced matrix ensures all 5 members own real ML/engineering code, cross-review another teammate's artifacts (preventing single-person bottlenecks or leakage), and have concrete material to present orally!

## 11.2 Human-only approvals

Software defaults or AI suggestions **never** constitute approval. Human teammates (and instructor where applicable) must approve: course rules (`D03`), dataset provenance/IRB (`D04`), cleaning exclusions (`D06`), split/threshold policy (`D05`/`D10`), final selected candidate freeze (`G06`), app safety copy (`D13`), contribution & AI declarations (`D12`), and final submission (`G08`).

<a id="os-12"></a>
# 12. Daily research operations and milestone control

Anchored to the confirmed **`CSE431` Final Deadline: Friday, 11 December 2026** (`01 Dec – 11 Dec 2026`, 10-day compressed delivery plan with internal `10 Dec` freeze buffer; exact clock time & intermediate instructor check-ins remain `OPEN` under `D03`):

| Stage | Steps | Exit gate | Core deliverable bundle | Target Window (`01–11 Dec 2026`) |
|---|---|---|---|---|
| `S01` Kickoff, industry framing & governance | `001`–`004` | `G01` | Roster/roles (`D01`/`D02`), `CSE431` rules (`D03`), industry brief, repo + AI/contribution logs | `Tue 01 Dec 2026` |
| `S02` Dataset provenance, quality audit & EDA | `005`–`011` | `G02` | Dataset card (`D04` Mendeley DOI), immutable `DS001` + `utf-8-sig` loader, anomaly audit, `01_eda_audit.ipynb`, `>=4` charts | `Tue 01 – Wed 02 Dec 2026` |
| `S03` Contract, split, cleaning, FE & Pipelines | `012`–`018` | `G03` | `feature_contract.md`, `evaluation_protocol_v1.md`, `SPLIT001`, cleaning `DEC`s, CV FE ablation, `Pipeline` factory, leakage audit | `Wed 02 – Thu 03 Dec 2026` |
| `S04` Eight+ baseline models across `>=5` families | `019`–`027` | `G04` | Shared runner, unit-checked metric script, `8+` baseline `RUN` records, comparable CV baseline table/plots | `Thu 03 – Fri 04 Dec 2026` |
| `S05` Tuning, XAI & candidate freeze | `028`–`036` | `G05`, `G06` | `>=3` CV tuning searches + before/after table, SHAP/LIME/perm XAI (with OHE aggregation), frozen candidate + hashed `.joblib` | `Sat 05 – Sun 06 Dec 2026` |
| `S06` Bilingual industry app & integration | `037`–`042` | `G07` | Bilingual app UI, strict input validator, safety disclaimer, hash-verified wrapper, parity & clean-clone tests | `Mon 07 – Tue 08 Dec 2026` |
| `S07` Held-out test, 17-sec report, 10-topic slides & release | `043`–`047` | `G08` | Single untouched held-out `EVAL`, error/subgroup checks, 17-sec PDF report, 10-topic slides (all IDs in every footer), rehearsal, upload receipt | `Wed 09 – Fri 11 Dec 2026` *(Internal target Thu 10 Dec)* |
| `S08` Optional post-course publication study | `048`–`050` | `G09` | Literature gap memo, IRB/minor-ethics & TRIPOD+AI/PROBAST+AI design, journal go/no-go | After `11 Dec 2026` |

**Daily status rule:** Every active workday, owners post: `STEP / Status (Not Started | In Progress | Completed) / Artifact & Commit / Reviewer / Blocker / Next action`. "Works on my laptop" without a pushed/shared artifact is not `Completed`.

<a id="os-13"></a>
# 13. Quality gates, risks and completion

## 13.1 Gate state model & matrix

States: `NOT ASSESSED` | `OPEN` | `PASS` | `FAIL` | `STALE` (triggered whenever an upstream data, split, feature, preprocessing, or threshold version changes).

| Gate | Assessment step | Minimum criteria to `PASS` | Blocks / invalidation |
|---|---|---|---|
| `G01` Scope & governance | `STEP-004` | `D01`–`D03`, `D14` recorded; 5-member matrix assigned; industry framing covers all 5 Sec. 2 points; repo & AI/contribution trackers live | Report/data claims; stale on scope/role/rubric change |
| `G02` Data & EDA | `STEP-011` | `DS001` SHA-256 preserved; `utf-8-sig` loader verified; all `1,018×23` counts & `max_temperature_f`/`district`/`fever_days`/`age<18` anomalies audited; `>=4` legible charts; bounded EDA observations | Splitting/modeling; stale on data/schema change |
| `G03` Data protocol & FE | `STEP-018` | `feature_contract.md` & `evaluation_protocol_v1.md` signed; `SPLIT001` disjoint; cleaning `DEC`s + FE ablation verified; all transforms strictly fold-local; reviewer leakage audit signed | Baselines/tuning; stale on split/FE/cleaning change |
| `G04` Baselines | `STEP-027` | `>=8` named estimators across `>=5` families (incl. ensemble + MLP) run on identical split/folds/metrics; hand-checked metric script; all logs/failures preserved | Tuning/selection; stale on model/data/protocol change |
| `G05` Tuning & XAI | `STEP-035` | `>=3` models tuned on training-only CV with before/after table; global & local XAI mapped back to original 22 features + survey-bias caveats documented | Freeze; stale on search/candidate/XAI change |
| `G06` Candidate freeze | `STEP-035`/`036` | Winning pipeline, config, threshold rule, `SPLIT001` hash, and serialized `.joblib` SHA-256 locked BEFORE opening held-out test set | Held-out evaluation; any post-test tweak invalidates test to exploratory |
| `G07` App readiness | `STEP-042` | Full pipeline loads by hash; bilingual input validation rejects invalid temp/text (`'8'`, `'Munshiganj'`); parity test passes; disclaimer visible; clean-clone launch passes | App release & live demo; stale on app/artifact change |
| `G08` Course submission | `STEP-047` | Held-out `EVAL` done once; 17-section PDF report & 10-topic slides (full IDs on every footer) consistent; 5-speaker + demo rehearsal; `<25%` AI log & contribution signatures; upload receipt | Course completion |
| `G09` Publication go/no-go | `STEP-050` | IRB/minor-data clearance verified; external/multi-center validation strategy; TRIPOD+AI & PROBAST+AI audit; supervisor/all-author signoff | Journal submission only |

## 13.2 Project-specific risk register

| ID | Risk / trigger | Likelihood / impact | Prevention | Contingency / recovery | Owner |
|---|---|---|---|---|---|
| `R01` | UTF-8 BOM breaks column lookup (`\ufeffage`) | High / Medium | Enforce `encoding='utf-8-sig'` and schema assertion in `STEP-006` | Fix intake script; verify no stale cached CSV exists | `M2` |
| `R02` | Dirty `max_temperature_f` (`'Munshiganj'`, `'8'`, `12 NaN`) crashes numeric casting or gets silently dropped | High / High | Explicit biological range sanitization -> `NaN` + fold-local median imputation (`D06`) + sensitivity run | Recompute affected `RUN`/`SPLIT`; never drop `14` rows undocumented | `M2`/`M1` |
| `R03` | `district` trailing spaces (`296` rows) & typos create train/test mismatch or leakage | High / High | Deterministic strip+title+spelling map + fold-local `OHE(min_frequency=...)` | Rebuild pipeline & rerun CV; document mapping | `M2` |
| `R04` | Shortcut reliance on `early_fatigue` / `early_appetite_loss` masks true generalizability | High / Medium | Audit via XAI + ablation check excluding/including dominant survey items; discuss collection bias | Frame honestly in Report Sec. 12 & 14; never claim clinical perfection | `M5`/`M1` |
| `R05` | Minor ages (`14–17`, `n=23`) or unknown data provenance creates ethics/redistribution block | Unknown / High | Verify `D04` immediately in `STEP-005`; keep raw CSV out of public Git until cleared | Restrict repo data; use synthetic demo presets in app; consult instructor | `M1` |
| `R06` | Global preprocessing or `SMOTE` before CV inflates CV/test metrics | Medium / High | Fold-local `Pipeline`/`ColumnTransformer` + `G03` independent code audit | Reset `G03`, re-run cleanly under new `RUN` IDs | `M4`/`M2` |
| `R07` | OHE dummy splitting makes SHAP plots unreadable (`cat__district_*`) | Medium / Medium | Aggregate Shapley values per original categorical predictor in `src/explainability/` | Regenerate plots with clear label mapping | `M5` |
| `R08` | Held-out test inspected before selection freeze | Medium / High | Lock `SPLIT001` test partition access until `G06` PASS (`STEP-043`) | Downgrade leaked evaluation to exploratory; disclose honestly | `M4` |
| `R09` | App duplicates preprocessing or accepts invalid bilingual/numeric input | Medium / High | Single `src/inference/` wrapper loading hashed `.joblib` + `A01`–`A14` test suite | Block demo until parity `<= 1e-9` passes | `M5`/`M2` |
| `R10` | Missing report section (`<17`), missing slide footer IDs, or AI usage `>= 25%` | Medium / High | Hard compliance checklist in `STEP-046`–`047`; weekly AI log audit (`D12`) | Re-edit slides/report & rewrite AI-heavy drafts by hand before upload | `M1`/all |

## 13.3 Completion states

- **Course project complete:** `G01`–`G08` `PASS`; single untouched held-out `EVAL` executed post-freeze; 17-section report, 10-topic slides (with all 5 IDs on title & every footer), `<25%` AI declaration, contributions, and working demo verified; submission receipt saved.
- **Publication-ready (`S08`):** Separate `G09` `PASS` after course submission.

<a id="os-14"></a>
# 14. Template library and session forms

Copy templates into `docs/` or `reports/`, mark unknown fields `OPEN`, and never fabricate values.

## 14.1 `T01` — Scope & industry brief (`docs/scope.md`)
```text
Project title / Course / Semester / Group #:
5 Members (Full Names & Student IDs):
Industry domain & significance:
Intended users & stakeholders:
Proposed ML solution & practical application:
Expected measurable outcomes:
Explicit non-diagnostic / clinical boundary:
Confirmed due dates & source:
Open decisions & owners:
```

## 14.2 `T02` — Decision record (`docs/decisions.md`)
```text
Decision ID / Date:
Question & affected STEP/Gate IDs:
Authority label (COURSE REQUIREMENT / PLANNING RECOMMENDATION / OPEN DECISION):
Options considered & trade-offs:
Selected rule & rationale:
Approvers:
Reopen trigger / Supersedes:
```

## 14.3 `T03` — Dataset card (`docs/dataset_card.md`)
Record official/collection source (`D04`), access/collection dates, SHA-256 (`2fe2621d...c31`), encoding (`utf-8-sig`), terms/IRB status (incl. `age 14–17`), `1,018 × 23` schema, target balance (`630/388`), all quality anomalies, geographic skew (`71.12%` Dhaka), and explicit unknowns.

## 14.4 `T04` — Data-quality audit (`reports/data_quality_v1.md`)
```text
DS001 SHA-256 / Raw shape:
Encoding & BOM verification:
Target classes & counts:
Missing / non-numeric / out-of-range temperature rows (exact indices):
Fever duration edge cases (0 days, >=15 days):
District whitespace, casing, spelling & rare-category summary:
Duplicate rows & duplicate feature vectors:
Age < 18 count & ethical/privacy status:
Cleaning decisions (DEC IDs) & sensitivity plan:
Reviewer / date:
```

## 14.5 `T05` — Evaluation protocol (`docs/evaluation_protocol_v1.md`)
```text
Protocol version / Date:
DS001 / SPLIT001 / feature_contract IDs:
Positive class (1 = Dengue Positive) & Negative class (0 = Dengue Negative):
Holdout ratio, stratification & seed:
CV splitter, fold count & seed:
Primary tuning/selection score & secondary metrics:
Threshold rule (fixed 0.50 vs training-OOF rule; NEVER test-selected):
Calibration & subgroup evaluation plan:
Freeze authorization rule & approvers:
```

## 14.6 `T06` — Experiment & tuning record (`reports/experiments/RUN####.md`)
```text
RUN / TUNE ID / Owner / Reviewer / Date:
Data, Split, Feature Set (Set A vs Set B) & Protocol hashes:
Estimator, Algorithm Family & Preprocessor branch:
Explicit Hyperparameters / Search grid & CV fold counts:
Random state, Python/sklearn versions & Git commit:
CV Mean ± SD metrics (Accuracy, Precision, Recall, Specificity, F1, ROC-AUC, PR-AUC):
Runtime, convergence warnings & failed candidates:
Deviations & next action:
```

## 14.7 `T07` — Explainability record (`reports/explainability/XAI###.md`)
```text
XAI ID / Model & Pipeline SHA-256:
Method (SHAP / LIME / Permutation) & package version:
Training background subset & sample size:
OHE-to-original-22-feature aggregation verification:
Local case selection rule (TP, TN, FN/borderline):
Global & local artifact paths + survey-bias caveats:
Reviewer & signoff date:
```

## 14.8 `T08` — App parity & validation record (`reports/app_tests/APP###.md`)
```text
App commit / requirements lock / Serialized pipeline SHA-256:
Test Case ID (A01-A14) & Input condition:
Expected validation / UI behavior:
Actual output & direct-joblib vs App parity diff (tolerance <= 1e-9):
Disclaimer & in-memory upload privacy verified:
Tester / Clean-environment OS / Date:
```

## 14.9 `T09` — Contribution & `<25%` AI-use entry (`docs/contributions.csv`, `docs/ai_use.md`)
```text
Date / Member ID / STEP ID:
Concrete work completed & Git commit / artifact link:
Independent peer reviewer & verification result:
AI tool used (or None) / Task scope / Affected artifact:
Human modifications, debugging & validation performed:
Estimated AI assistance share (under confirmed D12 formula):
Member confirmation signature & date:
```

## 14.10 `T10` — Gate assessment (`docs/gates.csv`), `T11` — Report claim map, `T12` — Publication memo
Follow exact schema definitions in Appendix B and Blueprint Appendix H.

<a id="appendix-a"></a>
# Appendix A. Canonical definitions

- **Course benchmark:** `Dengue_Raw_Research_Data_v1.csv` (`1,018` rows); reflects the supplied sample, not a nationally representative clinical trial cohort.
- **Positive class:** `Dengue Positive (ডেঙ্গু পজিটিভ)` (`1`).
- **Negative class:** `Dengue Negative (ডেঙ্গু নেগেটিভ)` (`0`).
- **Leakage:** Any flow of held-out test or validation-fold statistics (imputation medians, scaling means/SDs, rare-district cutoffs, feature selection, resampling, or threshold choices) across fold/split boundaries.
- **Full Pipeline:** Single Scikit-learn `Pipeline` bundling cleaning/imputation/encoding/FE/scaling + estimator, saved and verified by SHA-256.
- **Explainability:** Quantifying how inputs influence the fitted model's outputs; never proof of physiological causation.

<a id="appendix-b"></a>
# Appendix B. Registry catalog and minimum schemas

All CSVs use UTF-8, ISO dates (`YYYY-MM-DD`), explicit `OPEN` / `NOT APPLICABLE` markers (never silent blanks).

| Registry | File path | Minimum columns |
|---|---|---|
| Decisions | `docs/decisions.md` | ID, question, label, options, decision, approver, date, affected steps/gates |
| Responsibilities | `docs/responsibility_matrix.csv` | TaskID, deliverable, owner, reviewer, backup, due_date, decision_id, status |
| Milestones | `docs/milestone_evidence.csv` | Stage, due_date, status, owner, artifact_url, permission_checked, reviewer, blocker |
| Contributions | `docs/contributions.csv` | Date, MemberID, STEP, action, commit_or_path, reviewer, verified, member_confirm |
| AI Usage | `docs/ai_use.md` | Date, MemberID, tool, task, artifact, human_verification, est_percent, disclosure_ref |
| Literature | `reports/literature/papers.csv` | PaperID, title, authors, year, venue, DOI_URL, access_date, modality, sample, metrics, verified_by |
| Splits | `reports/splits/SPLIT001.csv` | RowIndex, row_sha256, target, partition, split_seed, source_sha256 |
| Models | `models/registry/model_registry.csv` | ModelID, family, preprocessing, params_yaml, run_id, pipeline_sha256, status |
| Experiments | `reports/experiments/` | RunID, model_id, feature_set, cv_folds, metrics_mean_sd, warnings, commit, status |
| Evaluations | `reports/evaluations/` | EvalID, model_id, partition, threshold, confusion_counts, metrics, script_rev, reviewer |
| Explainability | `reports/explainability/` | XaiID, model_sha256, method, background_n, ohe_mapped, cases, artifacts, reviewer |
| App Tests | `reports/app_tests/` | CaseID, input_condition, expected, actual, parity_diff, status, tester, date |

<a id="appendix-c"></a>
# Appendix C. Canonical stage map and dependency chain

```text
S01 (001–004 / G01) → S02 (005–011 / G02) → S03 (012–018 / G03) → S04 (019–027 / G04)
→ S05 (028–035 / G05 → 036 / G06 freeze) → S06 (037–042 / G07 app ready)
→ S07 (043–044 frozen held-out test → 045–047 / G08 course submission)
→ S08 (048–050 / G09 separate post-course journal go/no-go)
```

<a id="appendix-d"></a>
# Appendix D. Metric and model-family reference

With **`1 = Dengue Positive`** and **`0 = Dengue Negative`** at a locked threshold $t$:
- **Accuracy:** $(TP + TN) / (TP + TN + FP + FN)$
- **Dengue-Positive Precision:** $TP / (TP + FP)$
- **Dengue-Positive Recall (Sensitivity):** $TP / (TP + FN)$ (critical screening metric — minimizes missed dengue cases)
- **Specificity (Negative Recall):** $TN / (TN + FP)$ (controls false screening alarms)
- **F1-Score (Positive):** $2 \times \text{Precision} \times \text{Recall} / (\text{Precision} + \text{Recall})$
- **ROC-AUC & PR-AUC:** Threshold-independent ranking scores over continuous probability/decision outputs.

Family minimum coverage (`>=8` models, `>=5` families, `>=1` ensemble, `>=1` NN):
1. **Linear/Statistical:** Logistic Regression
2. **Distance-based:** K-Nearest Neighbors
3. **Kernel-based:** Support Vector Machine
4. **Single Tree:** Decision Tree
5. **Ensembles (Bagging/Randomized/Boosting):** Random Forest, Extra Trees, Gradient Boosting (and/or XGBoost/LightGBM)
6. **Neural Network:** MLP Classifier

<a id="appendix-e"></a>
# Appendix E. Acronyms and glossary

`BOM` (Byte Order Mark, `\xef\xbb\xbf`), `CBC` (Complete Blood Count), `CV` (Cross-Validation), `DEC` (Cleaning/Data Decision ID), `DS` (Immutable Raw Dataset Release), `EDA` (Exploratory Data Analysis), `FE` (Feature Engineering), `FN/FP/TN/TP` (False Negative/False Positive/True Negative/True Positive), `G` (Quality Gate), `IRB` (Institutional Review Board), `LIME` (Local Interpretable Model-agnostic Explanations), `MLP` (Multi-Layer Perceptron), `NS1` (Dengue Non-Structural Protein 1 antigen test), `OHE` (One-Hot Encoding), `OOF` (Out-Of-Fold predictions), `PR-AUC` (Precision-Recall Area Under Curve), `SHAP` (SHapley Additive exPlanations), `XAI` (Explainable AI).

<a id="appendix-f"></a>
# Appendix F. Source coverage and planning self-review

1. **Authoritative course guide:** `Untitled document.pdf` (4 pages; in workspace) — supplied 100% of project objectives, Healthcare domain criteria, Technical Requirements A–F, <25% AI Policy, 17-section Report structure, and 10-topic Presentation + footer ID rules.
2. **Authoritative data artifact:** `Dengue_Raw_Research_Data_v1.csv` (in workspace) — inspected directly via Python/byte audit on `2026-12-01` for exact hash, BOM, shape, dtypes, missingness, anomalies, whitespace, duplicates, age bounds, and univariate distributions.
3. **Structural templates:** `BREASTWISE_RESEARCH_OPERATING_SYSTEM.md`, `BREASTWISE_PROJECT_EXECUTION_BLUEPRINT.md`, and `ML Project Problem Statement (1).pdf` — used solely for planning governance architecture; none of their WDBC metrics, member names, or dates were copied as facts for this Dengue project.

<a id="appendix-g"></a>
# Appendix G. Publication-readiness checklist (`S08` / `G09`)

1. **Provenance & ethics:** Documented study design, consent, and IRB/institutional determination covering `23` adolescent records (`age 14–17`) and `dengue_result` diagnostic gold standard (NS1/IgM/PCR).
2. **Novel research question:** Narrow, primary clinical/methodological question verified against prior dengue-ML literature (`STEP-048`), not merely an 8-model comparison.
3. **External / temporal validity:** Address `71.12%` Dhaka concentration via external multi-district/hospital validation or temporal holdout (never reuse the exposed course test set as confirmatory).
4. **Statistical rigor:** Nested resampling, calibration (Brier/reliability), bootstrap uncertainty intervals, sensitivity analysis on `early_fatigue`/`early_appetite_loss` recall bias.
5. **Reporting & bias:** Completed `PROBAST+AI` and `TRIPOD+AI` checklists, verified venue fit (not quartile chasing), and signed author/supervisor approvals.

*End of DengueSense Research Operating System — v1.0.0.*
