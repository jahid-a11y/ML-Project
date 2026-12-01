# Experiment Record: RUN001 (`MODEL-LR-BASE`)

- **Estimator:** `Logistic Regression` (`sklearn.linear_model.LogisticRegression`)
- **Family:** `Linear / Statistical` | **Core Course Model:** `True`
- **Owner / Reviewer:** Jahidul Islam (M2) / Sanzida Akter Nupur (M4)
- **Data (`DS001`) SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`
- **Git Revision:** `15b9f44` | **Config SHA-256:** `0faf57bf53e01316...`
- **Preprocessing:** `Set A (22 base + temp_missing_flag)` | `scale_numeric=True`
- **Explicit Parameters:** `{'C': 1.0, 'l1_ratio': 0.0, 'solver': 'lbfgs', 'max_iter': 1000, 'class_weight': None, 'random_state': 42}`
- **Runtime (5-fold CV + Val fit):** `0.38 s`
- **Extra Convergence / Estimator Notes:** n_iter_=[32]
- **Warnings Captured (0):** None

## Training 5-Fold CV (`N = 712`) vs Validation Split (`N = 153`, `threshold = 0.50`)

| Metric | Train 5-Fold CV Mean ± SD | Validation Split (`N=153`) |
|---|---:|---:|
| Accuracy | `0.9775 ± 0.0082` | `0.9804` |
| Dengue Precision | `0.9799 ± 0.0130` | `0.9792` |
| Dengue Recall / Sensitivity | `0.9841 ± 0.0116` | `0.9895` |
| Specificity | `0.9667 ± 0.0216` | `0.9655` |
| Dengue F1 | `0.9819 ± 0.0066` | `0.9843` |
| Macro F1 | `0.9761 ± 0.0088` | `0.9791` |
| ROC-AUC | `0.9930 ± 0.0035` | `0.9831` |
| PR-AUC | `0.9958 ± 0.0022` | `0.9727` |
| Brier Score | `0.0235 ± 0.0059` | `0.0184` |

- **Validation Confusion Matrix (`N=153`):** `TP=94`, `FP=2`, `FN=1`, `TN=56`
- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`
