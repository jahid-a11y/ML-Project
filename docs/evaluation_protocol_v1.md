# Preregistered Evaluation & Split Protocol v1 (`T05` / `STEP-013`)

- **Protocol ID:** `EVAL_PROTOCOL_v1` (`2026-12-01`)
- **Dataset (`DS001`):** `data/raw/Dengue_Raw_Research_Data_v1.csv` (`N = 1,018`)
- **Decision Reference:** `D05` (user-directed `70 / 15 / 15` stratified Train/Validation/Test split), `D10`

## 1. Three-Way Partition Design (`70 / 15 / 15`)
- **Train (`70%`, `n = 712`):** Used for all model fitting, feature-engineering ablation, `5-fold StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` baseline comparison, and hyperparameter search (`GridSearchCV` / `RandomizedSearchCV`).
- **Validation (`15%`, `n = 153`):** Independent development validation split used to compare baseline & tuned candidates, inspect probability calibration (Brier score & reliability curves), lock any operating threshold (`D10`), and select unbiased local XAI examples.
- **Test (`15%`, `n = 153`):** Strictly held-out final confirmation split. **Never accessed** during cleaning, feature engineering, tuning, model selection, or threshold selection until `G06` freeze signoff.

## 2. Primary & Secondary Metrics (`1 = Dengue Positive`, `0 = Dengue Negative`)
All evaluations report identical metrics via `src/evaluation/metrics.py`:
- **Accuracy** (benchmarked explicitly against `61.89%` majority-class baseline)
- **Dengue-Positive Precision:** `TP / (TP + FP)`
- **Dengue-Positive Recall (Sensitivity):** `TP / (TP + FN)` *(primary screening safety priority)*
- **Specificity (Negative Recall):** `TN / (TN + FP)` *(controls false-alarm rate)*
- **Dengue-Positive F1 & Macro F1**
- **ROC-AUC & PR-AUC** (strictly from continuous `predict_proba[:, 1]` / `decision_function` scores)
- **Brier Score** (calibration error)

## 3. Threshold Policy (`D10`) & Freeze Rule
- **Default baseline threshold:** `0.50` across all baseline CV & validation tables.
- **Threshold optimization (training/validation only):** During `S05`, inspect `validation` / training-OOF trade-off between `0.50` and a screening threshold optimizing Youden's $J$ or `Sensitivity >= 0.92` subject to Specificity guardrails. Lock exact chosen threshold in `docs/freeze_manifest.md` BEFORE touching `test`.
- **Final fitted artifact (`STEP-036`):** Fit frozen winning pipeline on `train` (`N = 712`) so threshold & calibration derived against `val` (`N = 153`) remain exact and leak-free on final `test` (`N = 153`).
