# Tuning Record: TUNE001 (`TUNE-SVM` vs `MODEL-SVM-BASE`)

- **Model:** `Support Vector Machine (RBF, Calibrated)` | **Family:** `Distance & Kernel`
- **Owner / Reviewer:** Jahidul Islam (M2) / Sanzida Akter Nupur (M4)
- **Dataset (`DS001`) SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31` | **Git Revision:** `7f1facd`
- **Config Path & SHA-256:** `TUNE01_SVM.yaml` (`4ecd6ff89aec2a2e...`)
- **Search Strategy:** `GRID` (`120` candidates × `5` train folds, `refit=roc_auc`)
- **Runtime (Search + CV OOF + Val Eval):** `22.14 s`
- **Best Parameters:** `{"clf__estimator__C": 10.0, "clf__estimator__class_weight": "balanced", "clf__estimator__gamma": 0.01, "encoder__geo__min_frequency": 10}`
- **Search Trial Span (Train CV ROC-AUC):** Best `0.9959` | Train-Split Mean `0.9982` (Train-CV Gap `+0.0022`) | Worst Trial `0.9864`
- **Grid Boundary Hits:** ['clf__estimator__C=10.0 (upper bound)', 'clf__estimator__gamma=0.01 (lower bound)']
- **Warnings Captured (0):** None

## Before vs. After Optimization (`SPLIT001` Train 5-Fold CV `N=712` & Validation `N=153`)

| Metric | Baseline CV (`Mean ± SD`) | Tuned CV (`Mean ± SD`) | Δ CV Mean | Baseline Val (`N=153`) | Tuned Val (`N=153`) |
|---|---:|---:|---:|---:|---:|
| Accuracy | `0.9817 ± 0.0057` | `0.9775 ± 0.0082` | `-0.0042` | `0.9869` | `0.9869` |
| Dengue Precision | `0.9865 ± 0.0083` | `0.9799 ± 0.0145` | `-0.0066` | `0.9794` | `0.9794` |
| Dengue Recall / Sensitivity | `0.9841 ± 0.0116` | `0.9841 ± 0.0116` | `-0.0000` | `1.0000` | `1.0000` |
| Specificity | `0.9778 ± 0.0139` | `0.9668 ± 0.0245` | `-0.0110` | `0.9655` | `0.9655` |
| Dengue F1 | `0.9852 ± 0.0046` | `0.9819 ± 0.0065` | `-0.0033` | `0.9896` | `0.9896` |
| Macro F1 | `0.9807 ± 0.0060` | `0.9761 ± 0.0089` | `-0.0046` | `0.9860` | `0.9860` |
| ROC-AUC | `0.9947 ± 0.0026` | `0.9959 ± 0.0028` | `+0.0012` | `0.9980` | `0.9860` |
| PR-AUC | `0.9965 ± 0.0021` | `0.9977 ± 0.0014` | `+0.0012` | `0.9988` | `0.9836` |
| Brier Score | `0.0170 ± 0.0039` | `0.0172 ± 0.0039` | `+0.0002` | `0.0145` | `0.0127` |

- **Validation Confusion Matrix (Baseline vs Tuned, `threshold=0.50`):** `TP=95, FP=2, FN=0, TN=56` -> `TP=95, FP=2, FN=0, TN=56`
- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`
