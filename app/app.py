"""DengueWatch AI — Bilingual Clinical Decision Support Streamlit Application (STEP-040-041)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
# Ensure repository root precedes app/ directory so `import app` resolves to the package,
# not app/app.py when launched on Streamlit Community Cloud.
sys.path = [str(ROOT)] + [p for p in sys.path if p != str(ROOT)]
if "app" in sys.modules and getattr(sys.modules["app"], "__path__", None) is None:
    del sys.modules["app"]

from app.assets.copy_bilingual import SYNTHETIC_DEMO_PRESETS, UI_COPY
from app.validators import (
    CANONICAL_DISTRICTS,
    InputValidationError,
    VALID_AREA_DISPLAY,
    VALID_EXPOSURE_DISPLAY,
    VALID_GENDER_DISPLAY,
    VALID_YES_NO_DISPLAY,
    validate_batch_dataframe,
    validate_single_record,
)
from src.inference.predictor import DenguePredictor
from src.preprocessing.schema import PREDICTOR_COLUMNS

st.set_page_config(
    page_title="DengueWatch AI — Clinical Triage Support",
    page_icon="🦟",
    layout="wide",
)


@st.cache_resource
def load_verified_predictor() -> DenguePredictor:
    """Fail-closed frozen pipeline loader verified by SHA-256."""
    return DenguePredictor()


def _init_form_state() -> None:
    if "form_values" not in st.session_state:
        default_preset = SYNTHETIC_DEMO_PRESETS["Classic Suspected Case"]
        st.session_state.form_values = dict(default_preset["record"])
        st.session_state.temp_not_measured = bool(default_preset["temp_not_measured"])
        st.session_state.active_preset = "Classic Suspected Case"


def _apply_preset(preset_name: str) -> None:
    preset = SYNTHETIC_DEMO_PRESETS[preset_name]
    st.session_state.form_values = dict(preset["record"])
    st.session_state.temp_not_measured = bool(preset["temp_not_measured"])
    st.session_state.active_preset = preset_name


def _render_local_shap_figure(result) -> plt.Figure:
    sorted_items = sorted(result.local_shap.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10][::-1]
    names = [k for k, _ in sorted_items]
    vals = [v for _, v in sorted_items]
    cols = ["#d62728" if v >= 0 else "#1f77b4" for v in vals]

    fig, ax = plt.subplots(figsize=(8.0, 4.3))
    ax.barh(names, vals, color=cols, edgecolor="black", linewidth=0.6)
    ax.axvline(0.0, color="black", lw=1.0)
    ax.set_xlabel("Grouped SHAP Probability Shift (Δ P(Dengue Positive))")
    ax.set_title(
        f"Top-10 Symptom Drivers (Baseline P = {result.base_value:.3f} → Score = {result.screening_score:.3f})",
        fontsize=10.5,
        fontweight="bold",
    )
    plt.tight_layout()
    return fig


def _render_home_view(txt: dict[str, str], predictor: DenguePredictor) -> None:
    st.warning(f"**{txt['disclaimer_title']}**\n\n{txt['disclaimer_body']}")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Healthcare Triage Context / কেন এই সিস্টেম")
        st.markdown(
            """
            - **Outbreak Bottleneck:** Seasonal dengue surges overwhelm outpatient clinics in urban hubs like Dhaka before confirmatory lab tests (`NS1`, `IgM/IgG`, `CBC/platelet`) return.
            - **Intended Stakeholders:** Primary-care triage nurses, telemedicine intake staff, community clinic workers, and febrile citizens seeking structured symptom guidance.
            - **Bilingual 22-Feature Pipeline:** Accepts both English and বাংলা survey choices, enforces strict clinical bounds (`DEC001`–`004`), and uses the frozen **`TUNE-GB`** model locked prior to held-out testing (`G06`).
            """
        )
    with col2:
        st.subheader("Locked Frozen Pipeline Provenance (`G06`)")
        st.json(
            {
                "model_version": predictor.card["model_version"],
                "tune_id": predictor.card["tune_id"],
                "algorithm": predictor.card["display_name"],
                "feature_set": predictor.card["feature_set"],
                "operating_threshold": predictor.threshold,
                "artifact_sha256_short": predictor.artifact_sha256[:16] + "...",
                "held_out_test_status": predictor.card["held_out_test_status"],
            }
        )


def _render_screening_view(txt: dict[str, str], predictor: DenguePredictor) -> None:
    _init_form_state()
    st.warning(f"**{txt['disclaimer_title']}**\n\n{txt['disclaimer_body']}")

    st.markdown("#### Quick Synthetic Demo Presets / ডেমো রোগীর তথ্য (Zero Real Patient PII)")
    pcols = st.columns(len(SYNTHETIC_DEMO_PRESETS))
    for col, pname in zip(pcols, SYNTHETIC_DEMO_PRESETS.keys()):
        if col.button(pname, use_container_width=True, key=f"btn_preset_{pname}"):
            _apply_preset(pname)
            st.rerun()

    fv = st.session_state.form_values
    st.caption(f"Active preset baseline: `{st.session_state.get('active_preset', 'Custom')}`")

    with st.form("single_screening_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**1. Demographics & Residence / পরিচয় ও এলাকা**")
            age = st.number_input("Age / বয়স (1–120)", min_value=1, max_value=120, value=int(fv["age"]))
            gender = st.selectbox("Gender / লিঙ্গ", VALID_GENDER_DISPLAY, index=VALID_GENDER_DISPLAY.index(fv["gender"]))

            dist_options = list(CANONICAL_DISTRICTS) + ["Custom / Other District..."]
            cur_dist = fv["district"]
            dist_idx = dist_options.index(cur_dist) if cur_dist in dist_options else len(dist_options) - 1
            dist_sel = st.selectbox("District / জেলা", dist_options, index=dist_idx)
            custom_dist = st.text_input(
                "Custom District Name (optional) / অন্য জেলা লিখুন",
                value="" if dist_sel != "Custom / Other District..." else cur_dist,
            )
            district = custom_dist if dist_sel == "Custom / Other District..." else dist_sel

            area_type = st.selectbox("Area Type / এলাকার ধরন", VALID_AREA_DISPLAY, index=VALID_AREA_DISPLAY.index(fv["area_type"]))
            ever_dengue = st.selectbox("Past Dengue Infection / আগে ডেঙ্গু হয়েছিল?", VALID_YES_NO_DISPLAY, index=VALID_YES_NO_DISPLAY.index(fv["ever_dengue"]))
            hh_exp = st.selectbox("Household Dengue (14d) / বাসায় ১৪ দিনে ডেঙ্গু?", VALID_EXPOSURE_DISPLAY, index=VALID_EXPOSURE_DISPLAY.index(fv["household_dengue_exposure_14d"]))
            stag_water = st.selectbox("Stagnant Water Nearby / জমে থাকা পানি?", VALID_EXPOSURE_DISPLAY, index=VALID_EXPOSURE_DISPLAY.index(fv["stagnant_water"]))

        with c2:
            st.markdown("**2. Fever & Pain Scales / জ্বর ও ব্যথা**")
            fever_days = st.number_input("Fever Duration (days) / জ্বরের দিন (0–30)", min_value=0, max_value=30, value=int(fv["fever_days"]))
            temp_unknown = st.checkbox("Thermometer Not Measured / তাপমাত্রা মাপা হয়নি (Impute Median)", value=st.session_state.temp_not_measured)
            temp_raw = st.text_input("Max Temperature °F (95.0–108.0) / সর্বোচ্চ তাপমাত্রা (°F)", value=str(fv["max_temperature_f"]))
            headache = st.slider("Headache Severity (0–10) / মাথাব্যথা", 0, 10, int(fv["headache_severity"]))
            retro_pain = st.slider("Retro-orbital Pain (0–10) / চোখের পেছনে ব্যথা", 0, 10, int(fv["retro_orbital_pain"]))
            muscle_pain = st.slider("Muscle Pain (0–10) / পেশি ব্যথা", 0, 10, int(fv["muscle_pain"]))
            joint_pain = st.slider("Joint Pain (0–10) / গিঁটে ব্যথা", 0, 10, int(fv["joint_pain"]))
            vomit_day = st.number_input("Vomiting per Day / দিনে বমি (0–30)", min_value=0, max_value=30, value=int(fv["vomiting_per_day"]))

        with c3:
            st.markdown("**3. Early Symptoms / প্রাথমিক লক্ষণসমূহ**")
            early_nausea = st.selectbox("Early Nausea / বমি ভাব", VALID_YES_NO_DISPLAY, index=VALID_YES_NO_DISPLAY.index(fv["early_nausea"]))
            early_rash = st.selectbox("Early Rash / ত্বকে র‍্যাশ", VALID_YES_NO_DISPLAY, index=VALID_YES_NO_DISPLAY.index(fv["early_rash"]))
            early_bleeding = st.selectbox("Early Bleeding / রক্তপাত (নাক/মাড়ি)", VALID_YES_NO_DISPLAY, index=VALID_YES_NO_DISPLAY.index(fv["early_bleeding"]))
            early_ab_pain = st.selectbox("Early Abdominal Pain / পেটে তীব্র ব্যথা", VALID_YES_NO_DISPLAY, index=VALID_YES_NO_DISPLAY.index(fv["early_abdominal_pain"]))
            early_fatigue = st.selectbox("Early Fatigue / অতিরিক্ত দুর্বলতা", VALID_YES_NO_DISPLAY, index=VALID_YES_NO_DISPLAY.index(fv["early_fatigue"]))
            early_appetite = st.selectbox("Early Appetite Loss / ক্ষুধামন্দা", VALID_YES_NO_DISPLAY, index=VALID_YES_NO_DISPLAY.index(fv["early_appetite_loss"]))
            early_chills = st.selectbox("Early Chills / শীত-কাঁপুনি", VALID_YES_NO_DISPLAY, index=VALID_YES_NO_DISPLAY.index(fv["early_chills"]))
            early_diarrhea = st.selectbox("Early Diarrhea / ডায়রিয়া", VALID_YES_NO_DISPLAY, index=VALID_YES_NO_DISPLAY.index(fv["early_diarrhea"]))

        submitted = st.form_submit_button(txt["run_btn"], type="primary", use_container_width=True)

    if submitted:
        raw_rec = {
            "age": age,
            "gender": gender,
            "district": district,
            "area_type": area_type,
            "ever_dengue": ever_dengue,
            "household_dengue_exposure_14d": hh_exp,
            "stagnant_water": stag_water,
            "fever_days": fever_days,
            "max_temperature_f": temp_raw,
            "headache_severity": headache,
            "retro_orbital_pain": retro_pain,
            "muscle_pain": muscle_pain,
            "joint_pain": joint_pain,
            "vomiting_per_day": vomit_day,
            "early_nausea": early_nausea,
            "early_rash": early_rash,
            "early_bleeding": early_bleeding,
            "early_abdominal_pain": early_ab_pain,
            "early_fatigue": early_fatigue,
            "early_appetite_loss": early_appetite,
            "early_chills": early_chills,
            "early_diarrhea": early_diarrhea,
        }
        try:
            clean_df = validate_single_record(raw_rec, temp_not_measured=temp_unknown)
            result = predictor.predict_single(clean_df, include_shap=True)

            st.divider()
            st.warning(f"**{txt['disclaimer_title']}**\n\n{txt['disclaimer_body']}")

            if result.clinical_red_flags:
                st.error(
                    f"**{txt['red_flag_title']}**\n\n{txt['red_flag_body']}\n- "
                    + "\n- ".join(result.clinical_red_flags)
                )

            m1, m2, m3 = st.columns(3)
            m1.metric("Screening Result (Not Diagnosis)", result.screening_label)
            m2.metric("Model Screening Score", f"{result.screening_score:.4f}")
            m3.metric("Locked Operating Threshold", f"{result.operating_threshold:.2f}")

            st.caption(
                f"Lineage: `{result.tune_id}` (`{result.model_version}`) | Artifact SHA-256: `{result.artifact_sha256_short}...`"
            )
            fig_shap = _render_local_shap_figure(result)
            st.pyplot(fig_shap)
            plt.close(fig_shap)

        except InputValidationError as exc:
            st.error(f"Input Validation Blocked Model Execution: {exc}")

    # Optional In-Memory Batch CSV Screening
    with st.expander(txt["batch_header"], expanded=False):
        sample_df = pd.DataFrame([p["record"] for p in SYNTHETIC_DEMO_PRESETS.values()]).loc[:, list(PREDICTOR_COLUMNS)]
        st.download_button(
            "Download 3-Row Synthetic Sample CSV Template (Zero PII)",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="denguesense_sample_3rows.csv",
            mime="text/csv",
        )
        allow_na_temp = st.checkbox(
            "Allow missing `max_temperature_f` in batch CSV (triggers pipeline median imputation)",
            value=False,
        )
        uploaded_file = st.file_uploader("Upload 22-column Dengue CSV (processed in RAM only)", type=["csv"])
        if uploaded_file is not None:
            try:
                raw_batch = pd.read_csv(uploaded_file, encoding="utf-8-sig", keep_default_na=True)
                valid_batch = validate_batch_dataframe(raw_batch, allow_missing_temp=allow_na_temp)
                scored_batch = predictor.predict_batch(valid_batch)
                st.success(f"Validated & scored {len(scored_batch)} rows in memory (nothing written to disk).")
                st.dataframe(scored_batch[["age", "district", "max_temperature_f", "screening_score", "screening_flag", "clinical_red_flags"]].head(25), use_container_width=True)
                st.download_button(
                    "Download Scored Batch CSV",
                    data=scored_batch.to_csv(index=False).encode("utf-8"),
                    file_name="denguesense_batch_screening.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Batch CSV Rejected: {exc}")


def _render_performance_view() -> None:
    st.subheader("Dynamic Model Benchmarks & Explainability Artifacts")

    eval_path = ROOT / "reports" / "evaluations" / "EVAL001_final_test.json"
    if eval_path.exists():
        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
        st.success("Final Held-Out Test Confirmation (`N = 153`) Completed (`EVAL001`):")
        st.json(eval_data)
    else:
        st.info(
            "**Held-Out Test Partition (`SPLIT001` `test`, `N = 153`) Status: LOCKED / Pending Stage `S07` (`EVAL001`).**\n\n"
            "All tables and charts below come dynamically from 5-Fold Train CV (`N = 712`) and Validation (`N = 153`)."
        )

    tab1, tab2, tab3 = st.tabs(["Baselines (8 Models / 6 Families)", "Tuning & Calibration (S05)", "Global & Local XAI"])
    with tab1:
        st.dataframe(pd.read_csv(ROOT / "reports/tables/TAB04_baseline_cv_results.csv"), use_container_width=True)
        st.dataframe(pd.read_csv(ROOT / "reports/tables/TAB05_baseline_val_results.csv"), use_container_width=True)
        c1, c2 = st.columns(2)
        c1.image(str(ROOT / "reports/figures/FIG07_baseline_cv_comparison.png"), use_container_width=True)
        c2.image(str(ROOT / "reports/figures/FIG08_baseline_val_roc_pr.png"), use_container_width=True)

    with tab2:
        st.dataframe(pd.read_csv(ROOT / "reports/tables/TAB06_tuning_before_after.csv"), use_container_width=True)
        st.dataframe(pd.read_csv(ROOT / "reports/tables/TAB07_sensitivity_and_calibration.csv"), use_container_width=True)
        c1, c2 = st.columns(2)
        c1.image(str(ROOT / "reports/figures/FIG09_tuning_before_after.png"), use_container_width=True)
        c2.image(str(ROOT / "reports/figures/FIG10_cv_calibration_and_sensitivity.png"), use_container_width=True)

    with tab3:
        st.dataframe(pd.read_csv(ROOT / "reports/tables/TAB08_xai_global_importance.csv"), use_container_width=True)
        st.image(str(ROOT / "reports/figures/FIG11_shap_global_grouped.png"), use_container_width=True)
        st.image(str(ROOT / "reports/figures/FIG12_permutation_importance_cv.png"), use_container_width=True)
        st.image(str(ROOT / "reports/figures/FIG13_local_explanations_cases.png"), use_container_width=True)


def _render_safety_view() -> None:
    st.subheader("Dataset Provenance, Survey Bias & Clinical Deployment Caveats")
    st.markdown(
        """
        - **Dataset Provenance (`D04`):** Mendeley Data v1 (`DOI: 10.17632/t2h5528tc4.1`), *Early Detection of Dengue Infection Using Machine Learning: A Survey Dataset from Bangladesh* (`N = 1,018` rows: `630` Positive / `388` Negative). Target labels were self-reported in a bilingual questionnaire rather than hospital-linked PCR/NS1 lab records.
        - **Geographic Concentration (`71.12%` Dhaka):** Removing the `district` feature entirely changed `TUNE-GB` 5-fold OOF ROC-AUC by only `-0.0004` (`0.9947 -> 0.9943`), proving symptom rules drive discrimination rather than city lookup; unseen districts route safely into scikit-learn's `infrequent` OHE bucket.
        - **Survey Recall Patterns (`EDA RF17`):** Strong model sensitivity to `early_appetite_loss` (#2 SHAP) and `early_fatigue` (#6 SHAP) reflects retrospective survey recall associations rather than standalone biological causation.
        - **Symptom-Only Scope:** No hematocrit, platelet count, WBC, or NS1/IgM assay inputs exist in the schema. Always corroborate any screening flag with standard clinical examination and dengue laboratory testing.
        """
    )


def main() -> None:
    try:
        predictor = load_verified_predictor()
    except Exception as exc:
        st.error(f"Startup Failed Closed — Frozen Pipeline Integrity Error: {exc}")
        st.stop()
        return

    with st.sidebar:
        lang = st.radio("Language / ভাষা", ["en", "bn"], format_func=lambda k: "English" if k == "en" else "বাংলা", horizontal=True)
        txt = UI_COPY[lang]
        nav = st.radio(
            txt["nav_label"],
            [txt["nav_home"], txt["nav_screen"], txt["nav_perf"], txt["nav_safety"]],
        )
        st.divider()
        st.caption(
            f"**Frozen Model:** `{predictor.card['tune_id']}`\n\n"
            f"**Threshold:** `{predictor.threshold:.2f}`\n\n"
            f"**SHA-256:** `{predictor.artifact_sha256[:12]}...`"
        )

    st.title(txt["app_title"])
    st.caption(txt["app_subtitle"])

    if nav == txt["nav_home"]:
        _render_home_view(txt, predictor)
    elif nav == txt["nav_screen"]:
        _render_screening_view(txt, predictor)
    elif nav == txt["nav_perf"]:
        _render_performance_view()
    else:
        _render_safety_view()


if __name__ == "__main__":
    main()
