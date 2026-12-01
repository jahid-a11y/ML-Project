# Experiment Record: RUN008 (`MODEL-MLP-BASE`)

- **Estimator:** `MLP Classifier` (`sklearn.neural_network.MLPClassifier`)
- **Family:** `Neural Network` | **Core Course Model:** `True`
- **Owner / Reviewer:** Abdur Rahman Nayeem (M5) / Sanzida Akter Nupur (M4)
- **Data (`DS001`) SHA-256:** `2fe2621d35a42223e704b60581496e8a586a00913b16bc29393b46d4394f1c31`
- **Git Revision:** `b5bdefe` | **Config SHA-256:** `07657bd42b9ae5df...`
- **Preprocessing:** `Set A (22 base + temp_missing_flag)` | `scale_numeric=True`
- **Explicit Parameters:** `{'hidden_layer_sizes': [64, 32], 'activation': 'relu', 'solver': 'adam', 'alpha': 0.0001, 'learning_rate_init': 0.001, 'early_stopping': True, 'validation_fraction': 0.15, 'max_iter': 500, 'random_state': 42}`
- **Runtime (5-fold CV + Val fit):** `0.60 s`
- **Extra Convergence / Estimator Notes:** n_iter_=24
- **Warnings Captured (0):** None

## Training 5-Fold CV (`N = 712`) vs Validation Split (`N = 153`, `threshold = 0.50`)

| Metric | Train 5-Fold CV Mean ± SD | Validation Split (`N=153`) |
|---|---:|---:|
| Accuracy | `0.9621 ± 0.0123` | `0.9673` |
| Dengue Precision | `0.9684 ± 0.0109` | `0.9592` |
| Dengue Recall / Sensitivity | `0.9705 ± 0.0170` | `0.9895` |
| Specificity | `0.9484 ± 0.0182` | `0.9310` |
| Dengue F1 | `0.9693 ± 0.0101` | `0.9741` |
| Macro F1 | `0.9598 ± 0.0130` | `0.9649` |
| ROC-AUC | `0.9882 ± 0.0038` | `0.9799` |
| PR-AUC | `0.9925 ± 0.0031` | `0.9879` |
| Brier Score | `0.0427 ± 0.0082` | `0.0450` |

- **Validation Confusion Matrix (`N=153`):** `TP=94`, `FP=4`, `FN=1`, `TN=54`
- **Held-out Test Status:** `LOCKED / UNTOUCHED (N=153)`
