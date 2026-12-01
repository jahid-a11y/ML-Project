# Experiment Record: RUN005 (`MODEL-RF-BASE`)

- **Estimator:** `Random Forest` (`sklearn.ensemble.RandomForestClassifier`)
- **Family:** `Ensemble (Bagging)` | **Core Course Model:** `True`
- **Owner / Reviewer:** Sumaiya Islam Trisha (M3) / Sanzida Akter Nupur (M4)
- **Data (`DS001`) SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`
- **Git Revision:** `b5bdefe` | **Config SHA-256:** `8408718cfa4030f3...`
- **Preprocessing:** `Set A (22 base + temp_missing_flag)` | `scale_numeric=False`
- **Explicit Parameters:** `{'n_estimators': 200, 'criterion': 'gini', 'max_depth': None, 'max_features': 'sqrt', 'min_samples_leaf': 1, 'class_weight': None, 'random_state': 42, 'n_jobs': -1}`
- **Runtime (5-fold CV + Val fit):** `2.16 s`
- **Extra Convergence / Estimator Notes:** None
- **Warnings Captured (0):** None

## Training 5-Fold CV (`N = 712`) vs Validation Split (`N = 153`, `threshold = 0.50`)

| Metric | Train 5-Fold CV Mean ± SD | Validation Split (`N=153`) |
|---|---:|---:|
| Accuracy | `0.9733 ± 0.0113` | `0.9869` |
| Dengue Precision | `0.9774 ± 0.0123` | `0.9794` |
| Dengue Recall / Sensitivity | `0.9795 ± 0.0085` | `1.0000` |
| Specificity | `0.9631 ± 0.0203` | `0.9655` |
| Dengue F1 | `0.9785 ± 0.0091` | `0.9896` |
| Macro F1 | `0.9716 ± 0.0120` | `0.9860` |
| ROC-AUC | `0.9950 ± 0.0034` | `0.9967` |
| PR-AUC | `0.9965 ± 0.0030` | `0.9979` |
| Brier Score | `0.0250 ± 0.0065` | `0.0224` |

- **Validation Confusion Matrix (`N=153`):** `TP=95`, `FP=2`, `FN=0`, `TN=56`
- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`
