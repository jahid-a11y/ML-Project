# Explainability (XAI) Protocol & OHE Aggregation Contract (`STEP-033` / `D09`)

- **Date:** `2026-12-02`
- **Owner (`M5`):** Abdur Rahman Nayeem (`232-15-143`) | **Reviewers:** Jahidul Islam (`M2`), Sanzida Akter Nupur (`M4`)
- **Course Compliance:** `Untitled document.pdf` Sec. 3.E (`>= 1` XAI method justifying final candidate, plus global + local + permutation comparison).

## 1. Non-Leakage & Evaluation Boundary
- **Zero Test Access:** All XAI background distributions, Permutation Importance evaluations, SHAP attributions, and LIME local explanations use strictly **`SPLIT001` `train` (`N = 712`)** (as reference/background) and **`SPLIT001` `val` (`N = 153`)** (as held-out local/generalization evaluation before `G06` freeze). **`SPLIT001` `test` (`N = 153`)** is never touched.

## 2. Three Complementary XAI Pillars
1. **Primary Global & Local Explainer — `SHAP`:**
   - For tree ensembles (`RF`, `GB`): exact `shap.TreeExplainer` over the transformed feature space (`36` features), or `KernelExplainer` / `Explainer` on stratified training background (`n = 100`, `random_state = 42`) for probability outputs.
   - Guarantees additivity: `base_value + sum(phi_transformed) == model_prediction` within numerical tolerance (`<= 1e-6`).
2. **Secondary Global Generalization Check — `PermutationImportance`:**
   - Evaluated via `sklearn.inspection.permutation_importance` strictly on **Validation (`N = 153`)** using the full fitted `Pipeline` directly on the **raw 22 predictors** (`n_repeats = 20`, `scoring = "roc_auc"`, `random_state = 42`) — never on training fit rows alone, preventing memorization bias.
3. **Independent Local Fidelity Sanity Check — `LIME`:**
   - `LimeTabularExplainer` over standardized/encoded continuous representation compared against grouped local SHAP values on the same unbiased validation records.

## 3. OHE-to-Original-Predictor Aggregation Rule (`ohe_aggregator.py`)
- Multi-level categorical variables (`area_type`, `household_dengue_exposure_14d`, `stagnant_water`, `district`) split into multiple one-hot dummy columns inside `ColumnTransformer`.
- By **Shapley Additivity**, raw Shapley attributions `phi_j` across all dummy columns belonging to one parent column sum cleanly back into a single parent attribution (`phi_parent = sum_{j in parent} phi_j`).
- Missingness flag `temp_missing_flag` is merged into `max_temperature_f` (`merge_temp_flag = True`) when reporting exact 22-predictor importance, verified by `tests/test_ohe_aggregator.py`.

## 4. Unbiased Local Case Selection Rule
Three validation records from **`SPLIT001` `val` (`N = 153`)** are selected deterministically by algorithm (zero cherry-picking):
1. **Median-Confidence True Positive (`TP`)**: predicted `P(Dengue Positive)` closest to the median among correctly flagged positive cases.
2. **Median-Confidence True Negative (`TN`)**: predicted `P(Dengue Positive)` closest to the median among correctly flagged negative cases.
3. **Borderline / Misclassified Screening Case (`FN` or closest-to-`0.50` boundary)**: error or borderline sample (`abs(p - 0.50)` minimized) to inspect screening uncertainty honestly.

## 5. Mandatory Survey-Bias & Clinical Caveat Audit
Every XAI interpretation explicitly audits strong reliance on **`early_fatigue`** / **`early_appetite_loss`** (documented in `EDA RF17` where `No` responses yield `< 2%` sample positivity) and warns that negative associations (e.g., `early_abdominal_pain` or `early_diarrhea` if negative) reflect **questionnaire survey statistical associations / recall patterns**, NOT physiological protection.
