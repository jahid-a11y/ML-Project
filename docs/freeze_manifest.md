# Candidate Freeze Manifest & Gate `G05` / `G06` Sign-Off (`STEP-035`–`STEP-036`)

- **Freeze Date:** `2026-12-02`
- **Convener (`M4`):** Sanzida Akter Nupur (`232-15-759`) | **Reviewers:** All 5 Members (`M1`–`M5`)
- **Dataset (`DS001`) SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`
- **Locked Split (`SPLIT001`) SHA-256:** `c894faee70d12635f62f0d2c9a5d6b555f59c8efe4930b7eba1bc1e760e36674` (`712` Train / `153` Val / `153` Test)
- **Held-Out Test Isolation:** **VERIFIED UNTOUCHED (`N = 153`)** — zero test metrics entered candidate selection, tuning, calibration, XAI, or thresholding.

## 1. Frozen Winner Identification & Lineage

- **Selected Model ID:** `MODEL_FINAL` (`denguesense_pipeline_v1`)
- **Source Lineage:** `TUNE003` / `TUNE-GB` (`Gradient Boosting (Tuned)`, baseline `MODEL-GB-BASE`)
- **Family:** `Ensemble (Boosting)` (`sklearn.ensemble.GradientBoostingClassifier`)
- **Feature Contract (`D07`):** Canonical `Set A` (`22` base predictors + cleaner `temp_missing_flag`; `scale_numeric = False`, `include_fe = False`)
- **Exact Frozen Hyperparameters:**
  - `encoder__geo__min_frequency = 3`
  - `clf__n_estimators = 100`
  - `clf__learning_rate = 0.15`
  - `clf__max_depth = 2`
  - `clf__max_features = "sqrt"`
  - `clf__min_samples_leaf = 3`
  - `clf__subsample = 1.0`
  - `clf__random_state = 42`
- **Locked Operating Threshold (`D10`):** **`0.40`** (selected on Train OOF Youden's $J$ = `0.9427` with `Specificity = 0.9632 > 0.96` & `Sensitivity = 0.9795`, matching Validation `TP=95, FP=2, FN=0, TN=56`).
- **Serialized Artifact & Integrity:**
  - Path: `models/MODEL_FINAL/denguesense_pipeline_v1.joblib` (`26,976` bytes)
  - SHA-256: `24500057138fa5db3853d8bbbfd7fc074c231d81fcbad604975c50aae8c05737`
  - Card: `models/MODEL_FINAL/model_card.json` (`classes = [0, 1]`, `subprocess_reload_max_abs_diff = 0.0`)

## 2. Pre-Test Evidence Justifying `TUNE-GB` Over Shortlist Alternatives

| Model | Train CV ROC-AUC (`± SD`) | Validation ROC-AUC (`N=153`) | Validation PR-AUC | Validation Sensitivity / Spec | Validation Brier | No-District OOF AUC Δ |
|---|---|---|---|---|---|---|
| **`TUNE-GB` (Selected)** | **`0.9951 ± 0.0018`** | **`0.9989`** | **`0.9993`** | **`1.0000 / 0.9655`** (`FN=0`) | **`0.0127`** | `-0.0004` |
| `TUNE-SVM` | `0.9959 ± 0.0028` | `0.9860` | `0.9836` | `1.0000 / 0.9655` | `0.0127` | `+0.0001` |
| `TUNE-RF` | `0.9953 ± 0.0026` | `0.9975` | `0.9984` | `0.9895 / 0.9655` | `0.0234` | `-0.0008` |
| `TUNE-MLP` | `0.9926 ± 0.0050` | `0.9840` | `0.9923` | `0.9579 / 0.9655` | `0.0337` | `-0.0021` |

**Selection Rationale:**
1. **Tightest CV Stability & Highest Validation Discrimination:** `TUNE-GB` achieved the lowest CV fold variance (`SD = 0.0018`) across all tuned candidates AND ranked #1 on independent Validation discrimination (`0.9989` ROC-AUC, `0.9993` PR-AUC) with zero missed positive dengue cases (`FN = 0`).
2. **Native Probability Calibration (`Brier = 0.0127` Val):** Out-of-the-box calibrated without extra isotonic post-hoc fitting (`OOF Brier = 0.0204` vs `0.0207` isotonic).
3. **Symptom Robustness & Real-Time Exact XAI:** Dropping `district` changes OOF ROC-AUC by only `-0.0004`, proving clinical symptom patterns rather than Dhaka sampling skew drive decisions; native `TreeExplainer(interventional, probability)` yields exact explanations (`max additivity err = 7.87e-09`) in milliseconds for the `S06` bilingual clinical app.

**Gate Outcomes:** **`G05 PASS`** & **`G06 PASS`** — Authorized to build `S06` Clinical App (`STEP-037`–`042`) and execute single final `test` evaluation (`STEP-044` / `EVAL001`).
