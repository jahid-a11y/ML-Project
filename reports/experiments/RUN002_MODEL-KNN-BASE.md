# Experiment Record: RUN002 (`MODEL-KNN-BASE`)

- **Estimator:** `K-Nearest Neighbors` (`sklearn.neighbors.KNeighborsClassifier`)
- **Family:** `Distance-based` | **Core Course Model:** `True`
- **Owner / Reviewer:** Jahidul Islam (M2) / Sanzida Akter Nupur (M4)
- **Data (`DS001`) SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`
- **Git Revision:** `b5bdefe` | **Config SHA-256:** `6a07ff7249bd0e3d...`
- **Preprocessing:** `Set A (22 base + temp_missing_flag)` | `scale_numeric=True`
- **Explicit Parameters:** `{'n_neighbors': 5, 'weights': 'uniform', 'metric': 'minkowski', 'p': 2}`
- **Runtime (5-fold CV + Val fit):** `0.41 s`
- **Extra Convergence / Estimator Notes:** None
- **Warnings Captured (0):** None

## Training 5-Fold CV (`N = 712`) vs Validation Split (`N = 153`, `threshold = 0.50`)

| Metric | Train 5-Fold CV Mean ± SD | Validation Split (`N=153`) |
|---|---:|---:|
| Accuracy | `0.9634 ± 0.0122` | `0.9739` |
| Dengue Precision | `0.9751 ± 0.0147` | `0.9789` |
| Dengue Recall / Sensitivity | `0.9659 ± 0.0190` | `0.9789` |
| Specificity | `0.9594 ± 0.0246` | `0.9655` |
| Dengue F1 | `0.9703 ± 0.0101` | `0.9789` |
| Macro F1 | `0.9614 ± 0.0128` | `0.9722` |
| ROC-AUC | `0.9891 ± 0.0047` | `0.9806` |
| PR-AUC | `0.9887 ± 0.0055` | `0.9768` |
| Brier Score | `0.0270 ± 0.0080` | `0.0243` |

- **Validation Confusion Matrix (`N=153`):** `TP=93`, `FP=2`, `FN=2`, `TN=56`
- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`
