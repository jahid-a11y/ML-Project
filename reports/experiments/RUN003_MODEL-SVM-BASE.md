# Experiment Record: RUN003 (`MODEL-SVM-BASE`)

- **Estimator:** `Support Vector Machine (RBF)` (`sklearn.svm.SVC`)
- **Family:** `Kernel-based` | **Core Course Model:** `True`
- **Owner / Reviewer:** Jahidul Islam (M2) / Sanzida Akter Nupur (M4)
- **Data (`DS001`) SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`
- **Git Revision:** `15b9f44` | **Config SHA-256:** `f3ec6c1e0b4d05bb...`
- **Preprocessing:** `Set A (22 base + temp_missing_flag)` | `scale_numeric=True`
- **Explicit Parameters:** `{'kernel': 'rbf', 'C': 1.0, 'gamma': 'scale', 'probability': True, 'class_weight': None, 'random_state': 42}`
- **Runtime (5-fold CV + Val fit):** `0.49 s`
- **Extra Convergence / Estimator Notes:** n_iter_=[321]
- **Warnings Captured (1):** ['FutureWarning: The `probability` parameter was deprecated in 1.9 and will be removed in version 1.11. Use `CalibratedClassifierCV(SVC(), ensemble=False)` instead of `SVC(probability=True)`']

## Training 5-Fold CV (`N = 712`) vs Validation Split (`N = 153`, `threshold = 0.50`)

| Metric | Train 5-Fold CV Mean ± SD | Validation Split (`N=153`) |
|---|---:|---:|
| Accuracy | `0.9817 ± 0.0057` | `0.9869` |
| Dengue Precision | `0.9865 ± 0.0083` | `0.9794` |
| Dengue Recall / Sensitivity | `0.9841 ± 0.0116` | `1.0000` |
| Specificity | `0.9778 ± 0.0139` | `0.9655` |
| Dengue F1 | `0.9852 ± 0.0046` | `0.9896` |
| Macro F1 | `0.9807 ± 0.0060` | `0.9860` |
| ROC-AUC | `0.9947 ± 0.0026` | `0.9980` |
| PR-AUC | `0.9965 ± 0.0021` | `0.9988` |
| Brier Score | `0.0170 ± 0.0039` | `0.0145` |

- **Validation Confusion Matrix (`N=153`):** `TP=95`, `FP=2`, `FN=0`, `TN=56`
- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`
