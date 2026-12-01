# Experiment Record: RUN009 (`MODEL-XGB-BASE`)

- **Estimator:** `XGBoost` (`xgboost.XGBClassifier`)
- **Family:** `Ensemble (Boosting)` | **Core Course Model:** `False`
- **Owner / Reviewer:** Sumaiya Islam Trisha (M3) / Sanzida Akter Nupur (M4)
- **Data (`DS001`) SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`
- **Git Revision:** `15b9f44` | **Config SHA-256:** `a003b226e97d596f...`
- **Preprocessing:** `Set A (22 base + temp_missing_flag)` | `scale_numeric=False`
- **Explicit Parameters:** `{'n_estimators': 200, 'learning_rate': 0.1, 'max_depth': 4, 'subsample': 0.8, 'colsample_bytree': 0.8, 'eval_metric': 'logloss', 'random_state': 42, 'n_jobs': -1}`
- **Runtime (5-fold CV + Val fit):** `2.32 s`
- **Extra Convergence / Estimator Notes:** None
- **Warnings Captured (0):** None

## Training 5-Fold CV (`N = 712`) vs Validation Split (`N = 153`, `threshold = 0.50`)

| Metric | Train 5-Fold CV Mean ± SD | Validation Split (`N=153`) |
|---|---:|---:|
| Accuracy | `0.9747 ± 0.0106` | `0.9869` |
| Dengue Precision | `0.9755 ± 0.0146` | `0.9794` |
| Dengue Recall / Sensitivity | `0.9841 ± 0.0091` | `1.0000` |
| Specificity | `0.9594 ± 0.0246` | `0.9655` |
| Dengue F1 | `0.9797 ± 0.0084` | `0.9896` |
| Macro F1 | `0.9731 ± 0.0113` | `0.9860` |
| ROC-AUC | `0.9927 ± 0.0039` | `0.9982` |
| PR-AUC | `0.9953 ± 0.0032` | `0.9989` |
| Brier Score | `0.0208 ± 0.0096` | `0.0138` |

- **Validation Confusion Matrix (`N=153`):** `TP=95`, `FP=2`, `FN=0`, `TN=56`
- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`
