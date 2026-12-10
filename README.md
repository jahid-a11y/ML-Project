# An Explainable Machine Learning-Based Dengue Risk Prediction and Clinical Decision Support System

**Course:** `CSE431` — Machine Learning | **Instructor:** Shahriar Shakil | **Group:** Group 6 | **Final Deadline:** Friday, 11 December 2026 | **Domain:** Healthcare (Early Dengue Triage & Screening Support)

> **Non-Diagnostic Educational Notice:** This project is an academic machine-learning prototype built on the Mendeley Data survey dataset *"Early Detection of Dengue Infection Using Machine Learning: A Survey Dataset from Bangladesh"* ([DOI: `10.17632/t2h5528tc4.1`](https://doi.org/10.17632/t2h5528tc4.1); `Dengue_Raw_Research_Data_v1.csv`). It is **not** a medical device and must **not** be used to diagnose, confirm, or rule out dengue infection, nor to replace laboratory testing (NS1, IgM/IgG, CBC) or qualified medical care.

## Team Roster (Group 6)

| Slot | Student Full Name | Student ID | Provisional Primary Ownership (`D02`) |
|---|---|---|---|
| `M1` | Rakib Mondol | `232-15-146` | Coordination, scope, dataset provenance (`D04`), EDA, report editorial integration |
| `M2` | Jahidul Islam | `232-15-258` | `utf-8-sig` intake, cleaning `DEC` rules, bilingual contract, `SPLIT001`, FE, **LR / KNN / SVM** |
| `M3` | Sumaiya Islam Trisha | `232-15-700` | Tree & Ensemble suite (**Decision Tree, Random Forest, Extra Trees, Gradient Boosting / XGBoost**) |
| `M4` | Sanzida Akter Nupur | `232-15-759` | Metric contract, tuning orchestration, calibration, frozen `EVAL001`, error & subgroup analysis |
| `M5` | Abdur Rahman Nayeem | `232-15-143` | **MLP Classifier**, **SHAP/LIME** explainability + OHE aggregation, bilingual web application (`app/`) |

## Governing Documents

- [Research Operating System](./DENGUESENSE_RESEARCH_OPERATING_SYSTEM.md) — Rules, data-quality bounds, leakage prevention, `<25%` AI policy, gates `G01`–`G09`.
- [Project Execution Blueprint](./DENGUESENSE_PROJECT_EXECUTION_BLUEPRINT.md) — 50-step execution playbook (`STEP-001`–`STEP-050`) across Stages `S01`–`S08`.

## Repository Structure

```text
data/raw/         Read-only raw dataset (excluded from Git by default until D04/D14 clearance)
notebooks/        Reproducible EDA, feature-engineering ablation, and exploration notebooks
src/              Single source of truth for data loading, preprocessing, models, metrics, XAI, inference
app/              Bilingual Streamlit/web screening app, input validators, and parity tests
models/registry/  Model cards, hashes, and registry metadata
reports/          Machine-generated figures, tables, run logs, evaluations, XAI outputs, releases
docs/             Scope brief, decisions, responsibility matrix, AI/contribution logs, gates
```

## Setup (Local Environment)

Observed host Python during initialization (`2026-12-01`): `Python 3.14.8`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Launch Bilingual Clinical Screening App & Run Tests (`S06`)

```powershell
# Run full test suite (pipeline + A01-A14 app validation & parity tests)
.\.venv\Scripts\python.exe -m pytest -v

# Start bilingual (English / বাংলা) Streamlit Clinical Decision Support Web App locally
.\.venv\Scripts\streamlit.exe run app/app.py
```

## Public Hosting on Streamlit Community Cloud (`share.streamlit.io`)

Deploy straight from GitHub so anyone with the public link can access the app:

1. Sign in at `https://share.streamlit.io` with GitHub and click **Create app** -> **Yup, I have an app**.
2. Set **Repository:** `jahid-a11y/ML-Project`, **Branch:** `main`, **Main file path:** `app/app.py`.
3. Under **Advanced settings**, ensure **Python version** is `3.12`, `3.13`, or `3.14` (Streamlit Cloud automatically installs the lean `app/requirements.txt` runtime dependencies and loads the tracked frozen artifact `models/MODEL_FINAL/denguesense_pipeline_v1.joblib`).
4. Click **Deploy** to publish the public shareable URL.
