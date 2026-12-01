# Experiment Record: RUN006 (`MODEL-ET-BASE`)

- **Estimator:** `Extra Trees` (`sklearn.ensemble.ExtraTreesClassifier`)
- **Family:** `Ensemble (Randomized Trees)` | **Core Course Model:** `True`
- **Owner / Reviewer:** Sumaiya Islam Trisha (M3) / Sanzida Akter Nupur (M4)
- **Data (`DS001`) SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`
- **Git Revision:** `15b9f44` | **Config SHA-256:** `2f40557b8000f7de...`
- **Preprocessing:** `Set A (22 base + temp_missing_flag)` | `scale_numeric=False`
- **Explicit Parameters:** `{'n_estimators': 200, 'criterion': 'gini', 'max_depth': None, 'max_features': 'sqrt', 'bootstrap': False, 'class_weight': None, 'random_state': 42, 'n_jobs': -1}`
- **Runtime (5-fold CV + Val fit):** `2.03 s`
- **Extra Convergence / Estimator Notes:** None
- **Warnings Captured (0):** None

## Training 5-Fold CV (`N = 712`) vs Validation Split (`N = 153`, `threshold = 0.50`)

| Metric | Train 5-Fold CV Mean ± SD | Validation Split (`N=153`) |
|---|---:|---:|
| Accuracy | `0.9747 ± 0.0123` | `0.9739` |
| Dengue Precision | `0.9755 ± 0.0163` | `0.9789` |
| Dengue Recall / Sensitivity | `0.9841 ± 0.0091` | `0.9789` |
| Specificity | `0.9593 ± 0.0273` | `0.9655` |
| Dengue F1 | `0.9797 ± 0.0098` | `0.9789` |
| Macro F1 | `0.9730 ± 0.0132` | `0.9722` |
| ROC-AUC | `0.9938 ± 0.0043` | `0.9976` |
| PR-AUC | `0.9956 ± 0.0039` | `0.9985` |
| Brier Score | `0.0260 ± 0.0069` | `0.0242` |

- **Validation Confusion Matrix (`N=153`):** `TP=93`, `FP=2`, `FN=2`, `TN=56`
- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`
