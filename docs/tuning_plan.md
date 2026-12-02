# Preregistered Hyperparameter Tuning Plan (`STEP-028` / `D08`)

- **Date Locked:** `2026-12-02`
- **Authorized By:** Gate `G04 PASS` (Commit `f3319d1`)
- **Lead Coordinator (`M4`):** Sanzida Akter Nupur (`232-15-759`) | **Reviewers:** `M2`, `M3`, `M5`
- **Data Scope & Leakage Guardrail:**
  - All searches (`GridSearchCV` / `RandomizedSearchCV`) execute **strictly inside `SPLIT001` `train` (`N = 712`)** using identical `5-fold StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
  - Preprocessing steps (`DengueCleaner`, `NumericMedianImputer`, `StandardScaler`, rare-district `OneHotEncoder`) remain encapsulated inside each search `Pipeline`, including CV-local tuning of `encoder__geo__min_frequency`.
  - **`SPLIT001` `val` (`N = 153`)** is strictly isolated from CV selection and used post-search only to compare baseline vs. tuned candidates, inspect probability calibration/sensitivity, and set any screening threshold (`D10`).
  - **`SPLIT001` `test` (`N = 153`)** remains **100% LOCKED** until `G06` freeze signoff.

## Candidate Queue (`4` Distinct Estimators Across Distinct Algorithm Families; `>= 3` Required)

| RunID | Config | Baseline | Family | Search Method & Budget | Tuned Hyperparameters |
|---|---|---|---|---|---|
| `TUNE001` | `src/configs/TUNE01_SVM.yaml` | `MODEL-SVM-BASE` | Kernel (`Distance & Kernel`) | `GridSearchCV` (`120` candidates × 5 folds = `600` fits) | `C`, `gamma`, `class_weight`, `min_frequency` *(wrapped in `CalibratedClassifierCV(SVC, ensemble=False)` per `sklearn 1.9.1`)* |
| `TUNE002` | `src/configs/TUNE02_RF.yaml` | `MODEL-RF-BASE` | Ensemble (Bagging) | `RandomizedSearchCV` (`n_iter=36`, seed `42`) | `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`, `class_weight`, `min_frequency` |
| `TUNE003` | `src/configs/TUNE03_GB.yaml` | `MODEL-GB-BASE` | Ensemble (Boosting) | `RandomizedSearchCV` (`n_iter=36`, seed `42`) | `n_estimators`, `learning_rate`, `max_depth`, `min_samples_leaf`, `subsample`, `max_features`, `min_frequency` |
| `TUNE004` | `src/configs/TUNE04_MLP.yaml` | `MODEL-MLP-BASE` | Neural Network | `RandomizedSearchCV` (`n_iter=30`, seed `42`) | `hidden_layer_sizes`, `alpha`, `learning_rate_init`, `activation`, `min_frequency` *(fixed `max_iter=800`, `early_stopping=True`)* |

- **Primary Refit Metric (`D05`):** `roc_auc` (aligned with `protocol.yaml`). Secondary audit metrics: `Accuracy`, `Dengue Recall (Sensitivity)`, `Specificity`, `Dengue Pos F1`, `Macro F1`, `PR-AUC`, `Brier Score`, and train-vs-CV overfitting gap.
