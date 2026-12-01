# Experiment Record: RUN010 (`MODEL-LGBM-BASE`)

- **Estimator:** `LightGBM` (`lightgbm.LGBMClassifier`)
- **Family:** `Ensemble (Boosting)` | **Core Course Model:** `False`
- **Owner / Reviewer:** Sumaiya Islam Trisha (M3) / Sanzida Akter Nupur (M4)
- **Data (`DS001`) SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`
- **Git Revision:** `15b9f44` | **Config SHA-256:** `605a9d6e49bc596a...`
- **Preprocessing:** `Set A (22 base + temp_missing_flag)` | `scale_numeric=False`
- **Explicit Parameters:** `{'n_estimators': 200, 'learning_rate': 0.05, 'num_leaves': 31, 'subsample': 0.8, 'colsample_bytree': 0.8, 'random_state': 42, 'verbose': -1, 'n_jobs': -1}`
- **Runtime (5-fold CV + Val fit):** `1.08 s`
- **Extra Convergence / Estimator Notes:** n_iter_=200
- **Warnings Captured (0):** None

## Training 5-Fold CV (`N = 712`) vs Validation Split (`N = 153`, `threshold = 0.50`)

| Metric | Train 5-Fold CV Mean ± SD | Validation Split (`N=153`) |
|---|---:|---:|
| Accuracy | `0.9775 ± 0.0121` | `0.9804` |
| Dengue Precision | `0.9819 ± 0.0116` | `0.9694` |
| Dengue Recall / Sensitivity | `0.9818 ± 0.0091` | `1.0000` |
| Specificity | `0.9704 ± 0.0189` | `0.9483` |
| Dengue F1 | `0.9818 ± 0.0098` | `0.9845` |
| Macro F1 | `0.9761 ± 0.0129` | `0.9790` |
| ROC-AUC | `0.9929 ± 0.0030` | `0.9973` |
| PR-AUC | `0.9959 ± 0.0020` | `0.9983` |
| Brier Score | `0.0222 ± 0.0112` | `0.0154` |

- **Validation Confusion Matrix (`N=153`):** `TP=95`, `FP=3`, `FN=0`, `TN=55`
- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`
