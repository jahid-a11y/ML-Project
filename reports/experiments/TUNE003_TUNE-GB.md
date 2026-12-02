# Tuning Record: TUNE003 (`TUNE-GB` vs `MODEL-GB-BASE`)

- **Model:** `Gradient Boosting (Tuned)` | **Family:** `Ensemble (Boosting)`
- **Owner / Reviewer:** Sumaiya Islam Trisha (M3) / Sanzida Akter Nupur (M4)
- **Dataset (`DS001`) SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31` | **Git Revision:** `7f1facd`
- **Config Path & SHA-256:** `TUNE03_GB.yaml` (`977f9b9bd3e749db...`)
- **Search Strategy:** `RANDOMIZED` (`36` candidates × `5` train folds, `refit=roc_auc`)
- **Runtime (Search + CV OOF + Val Eval):** `15.03 s`
- **Best Parameters:** `{"encoder__geo__min_frequency": 3, "clf__subsample": 1.0, "clf__n_estimators": 100, "clf__min_samples_leaf": 3, "clf__max_features": "sqrt", "clf__max_depth": 2, "clf__learning_rate": 0.15}`
- **Search Trial Span (Train CV ROC-AUC):** Best `0.9951` | Train-Split Mean `0.9999` (Train-CV Gap `+0.0048`) | Worst Trial `0.9900`
- **Grid Boundary Hits:** ['encoder__geo__min_frequency=3 (lower bound)', 'clf__subsample=1.0 (upper bound)', 'clf__n_estimators=100 (lower bound)', 'clf__max_depth=2 (lower bound)', 'clf__learning_rate=0.15 (upper bound)']
- **Warnings Captured (0):** None

## Before vs. After Optimization (`SPLIT001` Train 5-Fold CV `N=712` & Validation `N=153`)

| Metric | Baseline CV (`Mean ± SD`) | Tuned CV (`Mean ± SD`) | Δ CV Mean | Baseline Val (`N=153`) | Tuned Val (`N=153`) |
|---|---:|---:|---:|---:|---:|
| Accuracy | `0.9634 ± 0.0130` | `0.9705 ± 0.0137` | `+0.0071` | `0.9804` | `0.9869` |
| Dengue Precision | `0.9684 ± 0.0130` | `0.9795 ± 0.0131` | `+0.0111` | `0.9792` | `0.9794` |
| Dengue Recall / Sensitivity | `0.9727 ± 0.0116` | `0.9727 ± 0.0154` | `+0.0000` | `0.9895` | `1.0000` |
| Specificity | `0.9484 ± 0.0218` | `0.9667 ± 0.0216` | `+0.0183` | `0.9655` | `0.9655` |
| Dengue F1 | `0.9705 ± 0.0104` | `0.9760 ± 0.0112` | `+0.0055` | `0.9843` | `0.9896` |
| Macro F1 | `0.9612 ± 0.0138` | `0.9688 ± 0.0145` | `+0.0076` | `0.9791` | `0.9860` |
| ROC-AUC | `0.9918 ± 0.0043` | `0.9951 ± 0.0018` | `+0.0033` | `0.9984` | `0.9989` |
| PR-AUC | `0.9947 ± 0.0031` | `0.9971 ± 0.0011` | `+0.0024` | `0.9990` | `0.9993` |
| Brier Score | `0.0253 ± 0.0099` | `0.0204 ± 0.0077` | `-0.0049` | `0.0148` | `0.0127` |

- **Validation Confusion Matrix (Baseline vs Tuned, `threshold=0.50`):** `TP=94, FP=2, FN=1, TN=56` -> `TP=95, FP=2, FN=0, TN=56`
- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`
