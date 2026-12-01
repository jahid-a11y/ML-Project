# Experiment Record: RUN004 (`MODEL-DT-BASE`)

- **Estimator:** `Decision Tree` (`sklearn.tree.DecisionTreeClassifier`)
- **Family:** `Tree-based` | **Core Course Model:** `True`
- **Owner / Reviewer:** Sumaiya Islam Trisha (M3) / Sanzida Akter Nupur (M4)
- **Data (`DS001`) SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`
- **Git Revision:** `15b9f44` | **Config SHA-256:** `efbed4852b37fc5b...`
- **Preprocessing:** `Set A (22 base + temp_missing_flag)` | `scale_numeric=False`
- **Explicit Parameters:** `{'criterion': 'gini', 'max_depth': None, 'min_samples_split': 2, 'min_samples_leaf': 1, 'class_weight': None, 'random_state': 42}`
- **Runtime (5-fold CV + Val fit):** `0.31 s`
- **Extra Convergence / Estimator Notes:** None
- **Warnings Captured (0):** None

## Training 5-Fold CV (`N = 712`) vs Validation Split (`N = 153`, `threshold = 0.50`)

| Metric | Train 5-Fold CV Mean ± SD | Validation Split (`N=153`) |
|---|---:|---:|
| Accuracy | `0.9381 ± 0.0164` | `0.9477` |
| Dengue Precision | `0.9570 ± 0.0249` | `0.9677` |
| Dengue Recall / Sensitivity | `0.9432 ± 0.0190` | `0.9474` |
| Specificity | `0.9299 ± 0.0412` | `0.9483` |
| Dengue F1 | `0.9497 ± 0.0130` | `0.9574` |
| Macro F1 | `0.9346 ± 0.0177` | `0.9448` |
| ROC-AUC | `0.9365 ± 0.0198` | `0.9478` |
| PR-AUC | `0.9376 ± 0.0221` | `0.9495` |
| Brier Score | `0.0619 ± 0.0164` | `0.0523` |

- **Validation Confusion Matrix (`N=153`):** `TP=90`, `FP=3`, `FN=5`, `TN=55`
- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`
