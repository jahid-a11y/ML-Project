# Tuning Record: TUNE004 (`TUNE-MLP` vs `MODEL-MLP-BASE`)

- **Model:** `MLP Classifier (Tuned)` | **Family:** `Neural Network`
- **Owner / Reviewer:** Abdur Rahman Nayeem (M5) / Sanzida Akter Nupur (M4)
- **Dataset (`DS001`) SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31` | **Git Revision:** `7f1facd`
- **Config Path & SHA-256:** `TUNE04_MLP.yaml` (`87a055d38fea07e3...`)
- **Search Strategy:** `RANDOMIZED` (`30` candidates × `5` train folds, `refit=roc_auc`)
- **Runtime (Search + CV OOF + Val Eval):** `8.44 s`
- **Best Parameters:** `{"encoder__geo__min_frequency": 5, "clf__learning_rate_init": 0.005, "clf__hidden_layer_sizes": [32], "clf__alpha": 0.0001, "clf__activation": "relu"}`
- **Search Trial Span (Train CV ROC-AUC):** Best `0.9926` | Train-Split Mean `0.9960` (Train-CV Gap `+0.0034`) | Worst Trial `0.9738`
- **Grid Boundary Hits:** ['clf__learning_rate_init=0.005 (upper bound)', 'clf__alpha=0.0001 (lower bound)']
- **Warnings Captured (0):** None

## Before vs. After Optimization (`SPLIT001` Train 5-Fold CV `N=712` & Validation `N=153`)

| Metric | Baseline CV (`Mean ± SD`) | Tuned CV (`Mean ± SD`) | Δ CV Mean | Baseline Val (`N=153`) | Tuned Val (`N=153`) |
|---|---:|---:|---:|---:|---:|
| Accuracy | `0.9621 ± 0.0123` | `0.9775 ± 0.0104` | `+0.0154` | `0.9673` | `0.9608` |
| Dengue Precision | `0.9684 ± 0.0109` | `0.9821 ± 0.0150` | `+0.0137` | `0.9592` | `0.9785` |
| Dengue Recall / Sensitivity | `0.9705 ± 0.0170` | `0.9818 ± 0.0116` | `+0.0113` | `0.9895` | `0.9579` |
| Specificity | `0.9484 ± 0.0182` | `0.9704 ± 0.0251` | `+0.0220` | `0.9310` | `0.9655` |
| Dengue F1 | `0.9693 ± 0.0101` | `0.9818 ± 0.0082` | `+0.0125` | `0.9741` | `0.9681` |
| Macro F1 | `0.9598 ± 0.0130` | `0.9761 ± 0.0111` | `+0.0163` | `0.9649` | `0.9586` |
| ROC-AUC | `0.9882 ± 0.0038` | `0.9926 ± 0.0050` | `+0.0044` | `0.9799` | `0.9840` |
| PR-AUC | `0.9925 ± 0.0031` | `0.9950 ± 0.0037` | `+0.0025` | `0.9879` | `0.9923` |
| Brier Score | `0.0427 ± 0.0082` | `0.0233 ± 0.0064` | `-0.0194` | `0.0450` | `0.0337` |

- **Validation Confusion Matrix (Baseline vs Tuned, `threshold=0.50`):** `TP=94, FP=4, FN=1, TN=54` -> `TP=91, FP=2, FN=4, TN=56`
- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`
