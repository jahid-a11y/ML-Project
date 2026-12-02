# Tuning Record: TUNE002 (`TUNE-RF` vs `MODEL-RF-BASE`)

- **Model:** `Random Forest (Tuned)` | **Family:** `Ensemble (Bagging)`
- **Owner / Reviewer:** Sumaiya Islam Trisha (M3) / Sanzida Akter Nupur (M4)
- **Dataset (`DS001`) SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31` | **Git Revision:** `7f1facd`
- **Config Path & SHA-256:** `TUNE02_RF.yaml` (`c4198be4bef385b9...`)
- **Search Strategy:** `RANDOMIZED` (`36` candidates × `5` train folds, `refit=roc_auc`)
- **Runtime (Search + CV OOF + Val Eval):** `32.19 s`
- **Best Parameters:** `{"encoder__geo__min_frequency": 10, "clf__n_estimators": 250, "clf__min_samples_split": 2, "clf__min_samples_leaf": 1, "clf__max_features": "sqrt", "clf__max_depth": 12, "clf__class_weight": "balanced"}`
- **Search Trial Span (Train CV ROC-AUC):** Best `0.9953` | Train-Split Mean `1.0000` (Train-CV Gap `+0.0047`) | Worst Trial `0.9923`
- **Grid Boundary Hits:** ['encoder__geo__min_frequency=10 (upper bound)', 'clf__min_samples_split=2 (lower bound)', 'clf__min_samples_leaf=1 (lower bound)']
- **Warnings Captured (0):** None

## Before vs. After Optimization (`SPLIT001` Train 5-Fold CV `N=712` & Validation `N=153`)

| Metric | Baseline CV (`Mean ± SD`) | Tuned CV (`Mean ± SD`) | Δ CV Mean | Baseline Val (`N=153`) | Tuned Val (`N=153`) |
|---|---:|---:|---:|---:|---:|
| Accuracy | `0.9733 ± 0.0113` | `0.9705 ± 0.0151` | `-0.0028` | `0.9869` | `0.9804` |
| Dengue Precision | `0.9774 ± 0.0123` | `0.9794 ± 0.0112` | `+0.0020` | `0.9794` | `0.9792` |
| Dengue Recall / Sensitivity | `0.9795 ± 0.0085` | `0.9727 ± 0.0170` | `-0.0068` | `1.0000` | `0.9895` |
| Specificity | `0.9631 ± 0.0203` | `0.9668 ± 0.0181` | `+0.0037` | `0.9655` | `0.9655` |
| Dengue F1 | `0.9785 ± 0.0091` | `0.9760 ± 0.0123` | `-0.0025` | `0.9896` | `0.9843` |
| Macro F1 | `0.9716 ± 0.0120` | `0.9688 ± 0.0159` | `-0.0028` | `0.9860` | `0.9791` |
| ROC-AUC | `0.9950 ± 0.0034` | `0.9953 ± 0.0026` | `+0.0003` | `0.9967` | `0.9975` |
| PR-AUC | `0.9965 ± 0.0030` | `0.9970 ± 0.0019` | `+0.0005` | `0.9979` | `0.9984` |
| Brier Score | `0.0250 ± 0.0065` | `0.0259 ± 0.0076` | `+0.0009` | `0.0224` | `0.0234` |

- **Validation Confusion Matrix (Baseline vs Tuned, `threshold=0.50`):** `TP=95, FP=2, FN=0, TN=56` -> `TP=94, FP=2, FN=1, TN=56`
- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`
