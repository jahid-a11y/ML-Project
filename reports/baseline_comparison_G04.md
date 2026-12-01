# Baseline Comparison & Gate `G04` Assessment (`STEP-026`–`STEP-027`)

- **Date:** `2026-12-01`
- **Evaluator (`M4`):** Sanzida Akter Nupur (`232-15-759`) | **Reviewers:** Jahidul Islam (`M2`), Sumaiya Islam Trisha (`M3`), Abdur Rahman Nayeem (`M5`), Rakib Mondol (`M1`)
- **Dataset (`DS001`):** `data/raw/Dengue_Raw_Research_Data_v1.csv` (`N = 1,018`)
- **Locked Split (`SPLIT001`):** `reports/splits/SPLIT001.csv` (`70 / 15 / 15` stratified: `train = 712`, `val = 153`, `test = 153`, seed `42`)
- **Feature Contract (`D06`/`D07`):** Canonical `Set A` (`include_fe = False`), fold-local median imputation + OHE (`min_frequency = 5`); `scale_numeric = True` for LR/KNN/SVM/MLP, `False` for Trees/Ensembles
- **Unified Runner & Artifacts:** `src/models/catalog.py`, `src/models/run_baseline.py`, `src/evaluation/metrics.py`, `src/evaluation/plot_baselines.py`, [`notebooks/03_baselines.ipynb`](file:///c:/Machine%20Learning%20Project/notebooks/03_baselines.ipynb)

## 1. Course Compliance Checklist (`Untitled document.pdf` Sec. 3.C & Gate `G04`)

| Criterion | Requirement | Observed Status | Result |
|---|---|---|---|
| Model Count | `>= 8` models | **10 models** (`MODEL-LR-BASE`, `MODEL-KNN-BASE`, `MODEL-SVM-BASE`, `MODEL-DT-BASE`, `MODEL-RF-BASE`, `MODEL-ET-BASE`, `MODEL-GB-BASE`, `MODEL-MLP-BASE`, `MODEL-XGB-BASE`, `MODEL-LGBM-BASE`) | `PASS` |
| Algorithm Families | `>= 5` distinct families | **6 families**: Linear/Statistical (`LR`), Distance-based (`KNN`), Kernel-based (`SVM`), Tree-based (`DT`), Ensembles (Bagging `RF`, Randomized Trees `ET`, Boosting `GB`/`XGB`/`LGBM`), Neural Network (`MLP`) | `PASS` |
| Mandatory Ensemble & NN | `>= 1` ensemble & `>= 1` neural network | **5 ensembles** (`RF`, `ET`, `GB`, `XGB`, `LGBM`) + **1 Neural Network** (`MLP Classifier`) | `PASS` |
| Metric Unit Verification | Hand-calculated confusion matrix + continuous score checks | `tests/test_metrics.py` + `tests/test_models.py` + leakage suite (`pytest -v`) | `PASS` |
| Held-Out Test Isolation | Zero `test` (`N=153`) evaluation before `G06` freeze | Baseline runner evaluates strictly on 5-fold Train CV (`N=712`) and Validation (`N=153`) | `PASS` |

## 2. Train 5-Fold Stratified CV Results (`N = 712`, `TAB04`)

Ordered by `roc_auc_mean` descending (verbatim from [`TAB04_baseline_cv_results.csv`](file:///c:/Machine%20Learning%20Project/reports/tables/TAB04_baseline_cv_results.csv)):

| Run | Model (`Display Name`) | Family | Scaled | Acc (Mean ± SD) | Sens / Recall | Specificity | Pos F1 | ROC-AUC (Mean ± SD) | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|---|---|---|
| `RUN005` | Random Forest | Ensemble (Bagging) | `False` | `0.9733 ± 0.0113` | `0.9795` | `0.9631` | `0.9785` | `0.9950 ± 0.0034` | `0.9965` | `0.0250` |
| `RUN003` | Support Vector Machine (RBF) | Kernel-based | `True` | `0.9817 ± 0.0057` | `0.9841` | `0.9778` | `0.9852` | `0.9947 ± 0.0026` | `0.9965` | `0.0170` |
| `RUN006` | Extra Trees | Ensemble (Randomized Trees) | `False` | `0.9747 ± 0.0123` | `0.9841` | `0.9593` | `0.9797` | `0.9938 ± 0.0043` | `0.9956` | `0.0260` |
| `RUN001` | Logistic Regression | Linear / Statistical | `True` | `0.9775 ± 0.0082` | `0.9841` | `0.9667` | `0.9819` | `0.9930 ± 0.0035` | `0.9958` | `0.0235` |
| `RUN010` | LightGBM | Ensemble (Boosting) | `False` | `0.9775 ± 0.0121` | `0.9818` | `0.9704` | `0.9818` | `0.9929 ± 0.0030` | `0.9959` | `0.0222` |
| `RUN009` | XGBoost | Ensemble (Boosting) | `False` | `0.9747 ± 0.0106` | `0.9841` | `0.9594` | `0.9797` | `0.9927 ± 0.0039` | `0.9953` | `0.0208` |
| `RUN007` | Gradient Boosting | Ensemble (Boosting) | `False` | `0.9634 ± 0.0130` | `0.9727` | `0.9484` | `0.9705` | `0.9918 ± 0.0043` | `0.9947` | `0.0253` |
| `RUN002` | K-Nearest Neighbors | Distance-based | `True` | `0.9634 ± 0.0122` | `0.9659` | `0.9594` | `0.9703` | `0.9891 ± 0.0047` | `0.9887` | `0.0270` |
| `RUN008` | MLP Classifier | Neural Network | `True` | `0.9621 ± 0.0123` | `0.9705` | `0.9484` | `0.9693` | `0.9882 ± 0.0038` | `0.9925` | `0.0427` |
| `RUN004` | Decision Tree | Tree-based | `False` | `0.9381 ± 0.0164` | `0.9432` | `0.9299` | `0.9497` | `0.9365 ± 0.0198` | `0.9376` | `0.0619` |

## 3. Validation Split Benchmark Results (`N = 153`, `threshold = 0.50`, `TAB05`)

Ordered by `roc_auc` descending (verbatim from [`TAB05_baseline_val_results.csv`](file:///c:/Machine%20Learning%20Project/reports/tables/TAB05_baseline_val_results.csv); **`test` split `N = 153` remains locked**):

| Run | Model | `TP / FP / FN / TN` | Accuracy | Sensitivity | Specificity | Pos F1 | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|---|---|---|---|---|---|
| `RUN007` | Gradient Boosting | `94 / 2 / 1 / 56` | `0.9804` | `0.9895` | `0.9655` | `0.9843` | `0.9984` | `0.9990` | `0.0148` |
| `RUN009` | XGBoost | `95 / 2 / 0 / 56` | `0.9869` | `1.0000` | `0.9655` | `0.9896` | `0.9982` | `0.9989` | `0.0138` |
| `RUN003` | Support Vector Machine (RBF) | `95 / 2 / 0 / 56` | `0.9869` | `1.0000` | `0.9655` | `0.9896` | `0.9980` | `0.9988` | `0.0145` |
| `RUN006` | Extra Trees | `93 / 2 / 2 / 56` | `0.9739` | `0.9789` | `0.9655` | `0.9789` | `0.9976` | `0.9985` | `0.0242` |
| `RUN010` | LightGBM | `95 / 3 / 0 / 55` | `0.9804` | `1.0000` | `0.9483` | `0.9845` | `0.9973` | `0.9983` | `0.0154` |
| `RUN005` | Random Forest | `95 / 2 / 0 / 56` | `0.9869` | `1.0000` | `0.9655` | `0.9896` | `0.9967` | `0.9979` | `0.0224` |
| `RUN001` | Logistic Regression | `94 / 2 / 1 / 56` | `0.9804` | `0.9895` | `0.9655` | `0.9843` | `0.9831` | `0.9727` | `0.0184` |
| `RUN002` | K-Nearest Neighbors | `93 / 2 / 2 / 56` | `0.9739` | `0.9789` | `0.9655` | `0.9789` | `0.9806` | `0.9768` | `0.0243` |
| `RUN008` | MLP Classifier | `94 / 4 / 1 / 54` | `0.9673` | `0.9895` | `0.9310` | `0.9741` | `0.9799` | `0.9879` | `0.0450` |
| `RUN004` | Decision Tree | `90 / 3 / 5 / 55` | `0.9477` | `0.9474` | `0.9483` | `0.9574` | `0.9478` | `0.9495` | `0.0523` |

## 4. Analytical Notes & `S05` Tuning Candidates

1. **Tight Top-Cluster Discrimination Within 1 SD:** Across Train 5-Fold CV, `Random Forest` (`0.9950 ± 0.0034` ROC-AUC), `SVM (RBF)` (`0.9947 ± 0.0026`, highest CV accuracy `0.9817`), `Extra Trees` (`0.9938`), `Logistic Regression` (`0.9930`), `LightGBM` (`0.9929`), and `XGBoost` (`0.9927`) sit within 1 SD of one another; premature single-winner declaration is withheld until `S05` tuning & calibration.
2. **Ensemble Stabilization vs. Single Decision Tree:** Unregularized single `Decision Tree` (`0.9365 ± 0.0198` CV ROC-AUC, `0.9478` Val ROC-AUC) lags ensembles by ~`0.05`–`0.06` ROC-AUC and misses `5` Dengue Positive validation cases (`FN = 5`), clearly demonstrating variance reduction from bagging (`RF`), randomized thresholds (`ET`), and gradient boosting (`GB`/`XGB`/`LGBM`).
3. **MLP Convergence & Calibration Headroom:** `MLP Classifier` converged cleanly (`n_iter_ = 24`, `0` warnings) at `0.9882` CV ROC-AUC (`Brier = 0.0427`) and `0.9799` Val ROC-AUC (`Brier = 0.0450`), leaving clear probability calibration and regularization tuning headroom for `S05`.
4. **Deprecation Audit (`RUN003`):** `RUN001`, `RUN002`, and `RUN004`–`RUN010` emitted `0` warnings; `RUN003` (`SVC`) captured 1 `scikit-learn 1.9.1` `FutureWarning` noting `SVC(probability=True)` deprecation in favor of `CalibratedClassifierCV(SVC(), ensemble=False)`. We retain raw baseline fidelity here and will adopt `CalibratedClassifierCV` cleanly in `S05`.
5. **Recommended `S05` Tuning Queue (`STEP-028`, `>= 3` distinct families):** Recommend preregistering **4** tuned models across 4 families: **SVM (RBF)** (Kernel), **Random Forest** (Bagging Ensemble), **XGBoost or Gradient Boosting** (Boosting Ensemble), and **MLP Classifier** (Neural Network).

**Gate Outcome:** **`G04 PASS`** — Authorized to proceed to `S05` (`STEP-028`–`STEP-036`).
