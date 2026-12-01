# Experiment Record: RUN007 (`MODEL-GB-BASE`)

- **Estimator:** `Gradient Boosting` (`sklearn.ensemble.GradientBoostingClassifier`)
- **Family:** `Ensemble (Boosting)` | **Core Course Model:** `True`
- **Owner / Reviewer:** Sumaiya Islam Trisha (M3) / Sanzida Akter Nupur (M4)
- **Data (`DS001`) SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`
- **Git Revision:** `b5bdefe` | **Config SHA-256:** `8bcf79cf6efccd21...`
- **Preprocessing:** `Set A (22 base + temp_missing_flag)` | `scale_numeric=False`
- **Explicit Parameters:** `{'n_estimators': 100, 'learning_rate': 0.1, 'max_depth': 3, 'subsample': 1.0, 'random_state': 42}`
- **Runtime (5-fold CV + Val fit):** `0.95 s`
- **Extra Convergence / Estimator Notes:** None
- **Warnings Captured (0):** None

## Training 5-Fold CV (`N = 712`) vs Validation Split (`N = 153`, `threshold = 0.50`)

| Metric | Train 5-Fold CV Mean ± SD | Validation Split (`N=153`) |
|---|---:|---:|
| Accuracy | `0.9634 ± 0.0130` | `0.9804` |
| Dengue Precision | `0.9684 ± 0.0130` | `0.9792` |
| Dengue Recall / Sensitivity | `0.9727 ± 0.0116` | `0.9895` |
| Specificity | `0.9484 ± 0.0218` | `0.9655` |
| Dengue F1 | `0.9705 ± 0.0104` | `0.9843` |
| Macro F1 | `0.9612 ± 0.0138` | `0.9791` |
| ROC-AUC | `0.9918 ± 0.0043` | `0.9984` |
| PR-AUC | `0.9947 ± 0.0031` | `0.9990` |
| Brier Score | `0.0253 ± 0.0099` | `0.0148` |

- **Validation Confusion Matrix (`N=153`):** `TP=94`, `FP=2`, `FN=1`, `TN=56`
- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`
