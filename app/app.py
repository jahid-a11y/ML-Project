"""DengueWatch AI — Bilingual Clinical Decision Support Streamlit Application (STEP-040-041)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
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
    initial_sidebar_state="collapsed",
)


@st.cache_resource
def load_verified_predictor() -> DenguePredictor:
    """Fail-closed frozen pipeline loader verified by SHA-256."""
    return DenguePredictor()


def _inject_theme_css(dark_mode: bool) -> None:
    """Apply clean Light/Dark theme + floating hamburger (☰) drawer styling."""
    if dark_mode:
        palette = {
            "bg": "#0b1120",
            "surface": "#111827",
            "card": "#1e293b",
            "border": "#334155",
            "text": "#f1f5f9",
            "muted": "#94a3b8",
            "accent": "#6366f1",
            "pill_bg": "#1e1b4b",
            "pill_text": "#c7d2fe",
            "pill_border": "#4f46e5",
            "ok_bg": "#064e3b",
            "ok_text": "#6ee7b7",
            "ok_border": "#059669",
            "warn_bg": "#422006",
            "warn_text": "#fde68a",
            "warn_border": "#b45309",
            "shadow": "0 4px 14px rgba(0, 0, 0, 0.45)",
        }
    else:
        palette = {
            "bg": "#ffffff",
            "surface": "#f8fafc",
            "card": "#ffffff",
            "border": "#e2e8f0",
            "text": "#0f172a",
            "muted": "#64748b",
            "accent": "#4f46e5",
            "pill_bg": "#eef2ff",
            "pill_text": "#4338ca",
            "pill_border": "#6366f1",
            "ok_bg": "#ecfdf5",
            "ok_text": "#047857",
            "ok_border": "#a7f3d0",
            "warn_bg": "#fefce8",
            "warn_text": "#854d0e",
            "warn_border": "#fde68a",
            "shadow": "0 4px 12px rgba(15, 23, 42, 0.08)",
        }

    dark_overrides = ""
    if dark_mode:
        dark_overrides = f"""
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], header[data-testid="stHeader"] {{
            background-color: {palette["bg"]} !important;
            color: {palette["text"]} !important;
        }}
        .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp label,
        .stApp li, .stApp span, [data-testid="stCaptionContainer"],
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"] {{
            color: {palette["text"]} !important;
        }}
        [data-testid="stForm"], [data-testid="stMetric"], [data-testid="stExpander"],
        div[data-baseweb="select"] > div, div[data-baseweb="input"] > div {{
            background-color: {palette["card"]} !important;
            border-color: {palette["border"]} !important;
            color: {palette["text"]} !important;
        }}
        div[data-baseweb="input"] input, div[data-baseweb="base-input"] input {{
            color: {palette["text"]} !important;
            -webkit-text-fill-color: {palette["text"]} !important;
        }}
        button[data-baseweb="tab"] {{
            color: {palette["muted"]} !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: #ffffff !important;
        }}
        [data-testid="stAlert"] {{
            background-color: {palette["card"]} !important;
            border-color: {palette["border"]} !important;
            color: {palette["text"]} !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="secondary"],
        [data-testid="stBaseButton-secondary"] {{
            background-color: {palette["card"]} !important;
            border-color: {palette["border"]} !important;
            color: {palette["text"]} !important;
        }}
        """

    st.markdown(
        f"""
        <style>
        /* Keep top header unobtrusive while showcasing the floating ☰ icon card */
        header[data-testid="stHeader"] {{
            background: transparent !important;
        }}
        [data-testid="stExpandSidebarButton"] {{
            width: 42px !important;
            height: 42px !important;
            border-radius: 12px !important;
            background-color: {palette["card"]} !important;
            border: 1px solid {palette["border"]} !important;
            box-shadow: {palette["shadow"]} !important;
            color: {palette["text"]} !important;
            opacity: 1 !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
            margin: 6px 0 0 6px !important;
        }}
        [data-testid="stExpandSidebarButton"] span,
        [data-testid="stExpandSidebarButton"] svg {{
            display: none !important;
        }}
        [data-testid="stExpandSidebarButton"]::after {{
            content: "\\2630";
            font-size: 19px;
            font-weight: 700;
            line-height: 1;
            color: {palette["text"]};
        }}
        [data-testid="stSidebarCollapseButton"] {{
            opacity: 1 !important;
        }}
        [data-testid="stSidebarCollapseButton"] button {{
            width: 36px !important;
            height: 36px !important;
            border-radius: 10px !important;
            background-color: {palette["card"]} !important;
            border: 1px solid {palette["border"]} !important;
            box-shadow: {palette["shadow"]} !important;
            color: {palette["text"]} !important;
        }}
        [data-testid="stSidebarCollapseButton"] button span,
        [data-testid="stSidebarCollapseButton"] button svg {{
            display: none !important;
        }}
        [data-testid="stSidebarCollapseButton"] button::after {{
            content: "\\2715";
            font-size: 15px;
            font-weight: 700;
            line-height: 1;
            color: {palette["text"]};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {palette["surface"]} !important;
            border-right: 1px solid {palette["border"]} !important;
        }}
        section[data-testid="stSidebar"] * {{
            color: {palette["text"]};
        }}
        section[data-testid="stSidebar"] div[data-testid="stButton"] button {{
            justify-content: flex-start !important;
            border-radius: 12px !important;
            padding: 0.55rem 0.85rem !important;
            font-weight: 500 !important;
            text-align: left !important;
            transition: all 0.15s ease;
        }}
        section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"] {{
            background-color: {palette["pill_bg"]} !important;
            color: {palette["pill_text"]} !important;
            border: 1px solid {palette["pill_border"]} !important;
            border-left: 4px solid {palette["accent"]} !important;
            box-shadow: {palette["shadow"]} !important;
            font-weight: 700 !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stButton"] button[kind="primary"] p {{
            color: {palette["pill_text"]} !important;
            font-weight: 700 !important;
        }}
        .dw-brand {{
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 4px 2px 12px 2px;
            border-bottom: 1px solid {palette["border"]};
            margin-bottom: 12px;
        }}
        .dw-brand-icon {{
            width: 42px;
            height: 42px;
            border-radius: 12px;
            background: linear-gradient(135deg, #4f46e5, #6366f1);
            color: #ffffff !important;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 20px;
            font-weight: 700;
            flex-shrink: 0;
        }}
        .dw-brand-title {{
            font-size: 1.08rem;
            font-weight: 700;
            line-height: 1.2;
            color: {palette["text"]} !important;
        }}
        .dw-brand-sub {{
            font-size: 0.78rem;
            color: {palette["muted"]} !important;
            margin-top: 2px;
        }}
        .dw-section-label {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: {palette["muted"]} !important;
            margin: 10px 0 6px 2px;
        }}
        .dw-integrity-card {{
            background-color: {palette["card"]};
            border: 1px solid {palette["border"]};
            border-radius: 14px;
            padding: 12px 14px;
            margin-top: 8px;
            font-size: 0.80rem;
        }}
        .dw-integrity-head {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
            font-weight: 700;
            color: {palette["muted"]} !important;
            font-size: 0.72rem;
            letter-spacing: 0.04em;
        }}
        .dw-sha-badge {{
            background-color: {palette["ok_bg"]};
            color: {palette["ok_text"]} !important;
            border: 1px solid {palette["ok_border"]};
            border-radius: 999px;
            padding: 2px 8px;
            font-size: 0.70rem;
            font-weight: 700;
        }}
        .dw-kv-row {{
            display: flex;
            justify-content: space-between;
            gap: 8px;
            padding: 3px 0;
            font-size: 0.78rem;
        }}
        .dw-kv-k {{
            color: {palette["muted"]} !important;
        }}
        .dw-kv-v {{
            font-family: monospace;
            font-weight: 700;
            color: {palette["text"]} !important;
            text-align: right;
        }}
        .dw-warn-card {{
            background-color: {palette["warn_bg"]};
            border: 1px solid {palette["warn_border"]};
            color: {palette["warn_text"]} !important;
            border-radius: 12px;
            padding: 10px 12px;
            font-size: 0.76rem;
            line-height: 1.45;
            margin-top: 10px;
        }}
        .dw-warn-card * {{
            color: {palette["warn_text"]} !important;
        }}
        .dw-eyebrow {{
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: {palette["accent"]} !important;
            text-transform: uppercase;
            margin-bottom: 4px;
        }}
        .dw-hero-title {{
            font-size: 2.05rem;
            font-weight: 800;
            line-height: 1.15;
            color: {palette["text"]} !important;
            margin: 0 0 6px 0;
        }}
        .dw-hero-sub {{
            font-size: 0.96rem;
            color: {palette["muted"]} !important;
            margin-bottom: 16px;
        }}
        .dw-banner-notice {{
            background-color: {palette["warn_bg"]};
            border: 1px solid {palette["warn_border"]};
            color: {palette["warn_text"]} !important;
            border-radius: 12px;
            padding: 12px 16px;
            font-size: 0.88rem;
            line-height: 1.5;
            margin-bottom: 18px;
        }}
        .dw-banner-notice * {{
            color: {palette["warn_text"]} !important;
        }}
        .dw-info-card {{
            background-color: {palette["card"]};
            border: 1px solid {palette["border"]};
            border-radius: 16px;
            padding: 18px 20px;
            box-shadow: {palette["shadow"]};
            height: 100%;
            margin-bottom: 14px;
        }}
        .dw-info-card-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {palette["text"]} !important;
            margin-bottom: 10px;
        }}
        .dw-info-card ul {{
            margin: 0;
            padding-left: 18px;
            color: {palette["text"]} !important;
            font-size: 0.90rem;
            line-height: 1.65;
        }}
        .dw-info-card li {{
            margin-bottom: 6px;
            color: {palette["text"]} !important;
        }}
        .dw-chip {{
            background-color: {palette["pill_bg"]};
            color: {palette["pill_text"]} !important;
            border: 1px solid {palette["pill_border"]};
            border-radius: 6px;
            padding: 1px 6px;
            font-family: monospace;
            font-size: 0.82rem;
            font-weight: 600;
        }}
        .dw-stat-card {{
            background-color: {palette["card"]};
            border: 1px solid {palette["border"]};
            border-radius: 14px;
            padding: 14px 18px;
            box-shadow: {palette["shadow"]};
            margin-bottom: 14px;
        }}
        .dw-stat-head {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: {palette["muted"]} !important;
            text-transform: uppercase;
            margin-bottom: 10px;
        }}
        .dw-bar {{
            display: flex;
            width: 100%;
            height: 10px;
            border-radius: 999px;
            overflow: hidden;
            margin-bottom: 8px;
        }}
        .dw-stat-foot {{
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 8px;
            font-size: 0.80rem;
            color: {palette["text"]} !important;
            font-weight: 500;
        }}
        .dw-team-card {{
            background-color: {palette["card"]};
            border: 1px solid {palette["border"]};
            border-radius: 16px;
            padding: 16px 16px 18px 16px;
            box-shadow: {palette["shadow"]};
            min-height: 175px;
            margin-bottom: 10px;
        }}
        .dw-avatar {{
            width: 40px;
            height: 40px;
            border-radius: 10px;
            background-color: {palette["pill_bg"]};
            color: {palette["pill_text"]} !important;
            border: 1px solid {palette["pill_border"]};
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 0.90rem;
            margin-bottom: 12px;
        }}
        .dw-member-name {{
            font-size: 0.98rem;
            font-weight: 700;
            color: {palette["text"]} !important;
            margin-bottom: 2px;
        }}
        .dw-member-id {{
            font-size: 0.84rem;
            font-weight: 600;
            color: {palette["accent"]} !important;
            margin-bottom: 8px;
            font-family: monospace;
        }}
        .dw-member-role {{
            font-size: 0.82rem;
            color: {palette["muted"]} !important;
            line-height: 1.4;
        }}
        .dw-main-hero-title {{
            font-size: 2.35rem;
            font-weight: 800;
            line-height: 1.1;
            color: {palette["text"]} !important;
            margin: 4px 0 6px 0;
        }}
        .dw-main-hero-sub {{
            font-size: 1.24rem;
            font-weight: 700;
            color: {palette["accent"]} !important;
            margin-bottom: 12px;
        }}
        .dw-main-hero-desc {{
            font-size: 0.96rem;
            color: {palette["muted"]} !important;
            line-height: 1.6;
            margin-bottom: 14px;
            max-width: 620px;
        }}
        .dw-hero-badges {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
            margin-bottom: 8px;
        }}
        .dw-hero-badge {{
            background-color: {palette["card"]};
            border: 1px solid {palette["border"]};
            color: {palette["text"]} !important;
            border-radius: 999px;
            padding: 4px 12px;
            font-size: 0.78rem;
            font-weight: 600;
        }}
        .dw-summary-card {{
            background-color: {palette["card"]};
            border: 1px solid {palette["border"]};
            border-radius: 18px;
            padding: 18px 20px;
            box-shadow: {palette["shadow"]};
            margin-bottom: 12px;
        }}
        .dw-summary-top {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 14px;
        }}
        .dw-summary-kicker {{
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: {palette["accent"]} !important;
        }}
        .dw-summary-id {{
            font-family: monospace;
            font-size: 0.80rem;
            font-weight: 700;
            color: {palette["muted"]} !important;
        }}
        .dw-summary-mid {{
            display: flex;
            align-items: center;
            gap: 14px;
            margin-bottom: 14px;
        }}
        .dw-ring {{
            width: 64px;
            height: 64px;
            border-radius: 50%;
            border: 4.5px solid {palette["accent"]};
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 800;
            font-size: 0.96rem;
            color: {palette["text"]} !important;
            flex-shrink: 0;
        }}
        .dw-ring-title {{
            font-size: 0.73rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: {palette["accent"]} !important;
            margin-bottom: 2px;
        }}
        .dw-ring-sub {{
            font-size: 0.84rem;
            color: {palette["muted"]} !important;
            line-height: 1.4;
        }}
        .dw-mini-grid {{
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 8px;
        }}
        .dw-mini-tile {{
            background-color: {palette["surface"]};
            border: 1px solid {palette["border"]};
            border-radius: 10px;
            padding: 8px 10px;
        }}
        .dw-mini-lbl {{
            font-size: 0.68rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            color: {palette["muted"]} !important;
            margin-bottom: 2px;
        }}
        .dw-mini-val {{
            font-size: 0.96rem;
            font-weight: 800;
            color: {palette["text"]} !important;
        }}
        {dark_overrides}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_app_state() -> None:
    if "active_view" not in st.session_state:
        st.session_state.active_view = "home"
    if "dark_mode" not in st.session_state:
        st.session_state.dark_mode = False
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


def _render_local_shap_figure(result, *, dark_mode: bool = False) -> plt.Figure:
    sorted_items = sorted(result.local_shap.items(), key=lambda kv: abs(kv[1]), reverse=True)[:10][::-1]
    names = [k for k, _ in sorted_items]
    vals = [v for _, v in sorted_items]

    bg = "#0f172a" if dark_mode else "#ffffff"
    fg = "#f1f5f9" if dark_mode else "#0f172a"
    pos_col = "#f87171" if dark_mode else "#d62728"
    neg_col = "#60a5fa" if dark_mode else "#1f77b4"
    cols = [pos_col if v >= 0 else neg_col for v in vals]

    fig, ax = plt.subplots(figsize=(8.0, 4.3), facecolor=bg)
    ax.set_facecolor(bg)
    ax.barh(names, vals, color=cols, edgecolor=fg, linewidth=0.5)
    ax.axvline(0.0, color=fg, lw=1.0)
    ax.set_xlabel("Grouped SHAP Probability Shift (Δ P(Dengue Positive))", color=fg)
    ax.set_title(
        f"Top-10 Symptom Drivers (Baseline P = {result.base_value:.3f} → Score = {result.screening_score:.3f})",
        fontsize=10.5,
        fontweight="bold",
        color=fg,
    )
    ax.tick_params(colors=fg)
    for spine in ax.spines.values():
        spine.set_color(fg)
    plt.tight_layout()
    return fig


def _render_home_view(txt: dict[str, str], predictor: DenguePredictor, lang: str) -> None:
    eval_path = ROOT / "reports" / "evaluations" / "EVAL001_final_test.json"
    if eval_path.exists():
        ev = json.loads(eval_path.read_text(encoding="utf-8"))["held_out_metrics"]
        k1_lbl, k1_val = "HELD-OUT SENS", f"{ev['pos_recall_sensitivity']*100:.2f}%"
        k2_lbl, k2_val = "SPECIFICITY", f"{ev['specificity']*100:.2f}%"
        k3_lbl, k3_val = "TEST ERRORS", f"{ev['fn']} FN / {ev['fp']} FP"
    else:
        k1_lbl, k1_val = "VAL SENSITIVITY", "100.00%"
        k2_lbl, k2_val = "SPECIFICITY", "96.55%"
        k3_lbl, k3_val = "VAL ERRORS", "0 FN / 2 FP"

    if lang == "bn":
        hero_h = "ডেঙ্গুওয়াচ AI"
        hero_s = "ডেঙ্গু ঝুঁকি স্ক্রিনিং ও ক্লিনিক্যাল সহায়তা সিস্টেম"
        hero_p = (
            "বাংলাদেশের Mendeley জরিপ ডেটাসেটে (N = 1,018, ২২টি দ্বিভাষিক ফিচার) প্রশিক্ষিত "
            "SHA-256 ভেরিফায়েড ও লিকেজ-মুক্ত Scikit-learn পাইপলাইনে চালিত একটি শিক্ষামূলক ক্লিনিক্যাল ট্রায়াজ প্রোটোটাইপ।"
        )
    else:
        hero_h = "DengueWatch AI"
        hero_s = "Dengue Risk Screening & Clinical Decision Support"
        hero_p = (
            "An educational machine-learning research prototype running a SHA-256 verified, leakage-safe "
            "Scikit-learn pipeline trained on the Mendeley Data Bangladesh Dengue Survey cohort (N = 1,018, 22 bilingual predictors)."
        )

    hero_l, hero_r = st.columns([1.3, 1.0])
    with hero_l:
        st.markdown(
            f"""
            <div class="dw-main-hero-title">{hero_h}</div>
            <div class="dw-main-hero-sub">{hero_s}</div>
            <div class="dw-main-hero-desc">{hero_p}</div>
            <div class="dw-hero-badges">
                <span class="dw-hero-badge">Mendeley Survey · 22 Features</span>
                <span class="dw-hero-badge">Frozen {predictor.card["tune_id"]} Pipeline</span>
                <span class="dw-hero-badge">Fail-Closed SHA-256</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hero_r:
        st.markdown(
            f"""
            <div class="dw-summary-card">
                <div class="dw-summary-top">
                    <span class="dw-summary-kicker">SELECTED MODEL SUMMARY</span>
                    <span class="dw-summary-id">{predictor.card["tune_id"]}</span>
                </div>
                <div class="dw-summary-mid">
                    <div class="dw-ring">0.9951</div>
                    <div>
                        <div class="dw-ring-title">5-FOLD CV ROC-AUC (TRAIN ONLY)</div>
                        <div class="dw-ring-sub">Selected from 12 candidates (8 baselines + 4 tuned families) with 0 warnings.</div>
                    </div>
                </div>
                <div class="dw-mini-grid">
                    <div class="dw-mini-tile">
                        <div class="dw-mini-lbl">{k1_lbl}</div>
                        <div class="dw-mini-val">{k1_val}</div>
                    </div>
                    <div class="dw-mini-tile">
                        <div class="dw-mini-lbl">{k2_lbl}</div>
                        <div class="dw-mini-val">{k2_val}</div>
                    </div>
                    <div class="dw-mini-tile">
                        <div class="dw-mini-lbl">{k3_lbl}</div>
                        <div class="dw-mini-val">{k3_val}</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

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
        st.subheader("Key Clinical Decision Support Capabilities")
        st.markdown(
            """
            - **WHO Warning-Sign Guardrail:** Deterministically triggers urgent physician escalation banners on early bleeding, severe abdominal pain, or persistent vomiting (`>= 3/day`) regardless of probability score.
            - **Real-Time Local XAI:** Aggregates one-hot SHAP attributions cleanly back to all 22 clinical symptoms so users inspect the exact symptom drivers behind every screening score.
            - **Zero-Disk Privacy & Cloud Readiness:** Evaluates both single-patient forms and uploaded batch CSVs strictly in memory with SHA-256 startup verification.
            """
        )


def _render_screening_view(txt: dict[str, str], predictor: DenguePredictor, *, dark_mode: bool) -> None:
    st.warning(f"**{txt['disclaimer_title']}**\n\n{txt['disclaimer_body']}")

    st.markdown("#### Quick Synthetic Demo Presets / ডেমো রোগীর তথ্য (Zero Real Patient PII)")
    pcols = st.columns(len(SYNTHETIC_DEMO_PRESETS))
    for col, pname in zip(pcols, SYNTHETIC_DEMO_PRESETS.keys()):
        if col.button(pname, width="stretch", key=f"btn_preset_{pname}"):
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

        submitted = st.form_submit_button(txt["run_btn"], type="primary", width="stretch")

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
            fig_shap = _render_local_shap_figure(result, dark_mode=dark_mode)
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
                st.dataframe(
                    scored_batch[["age", "district", "max_temperature_f", "screening_score", "screening_flag", "clinical_red_flags"]].head(25),
                    width="stretch",
                )
                st.download_button(
                    "Download Scored Batch CSV",
                    data=scored_batch.to_csv(index=False).encode("utf-8"),
                    file_name="denguesense_batch_screening.csv",
                    mime="text/csv",
                )
            except Exception as exc:
                st.error(f"Batch CSV Rejected: {exc}")


def _render_performance_view() -> None:
    st.markdown('<div class="dw-hero-title">Model Benchmarks, Final Test &amp; XAI</div>', unsafe_allow_html=True)

    eval_path = ROOT / "reports" / "evaluations" / "EVAL001_final_test.json"
    if eval_path.exists():
        eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
        m = eval_data["held_out_metrics"]
        st.success(
            f"**Final Held-Out Test Confirmation (`EVAL001`, N = {m['n_samples']}, Threshold {m['threshold']:.2f}) Completed:** "
            f"`TP={m['tp']}`, `FP={m['fp']}`, `FN={m['fn']}`, `TN={m['tn']}`"
        )
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Held-Out ROC-AUC", f"{m['roc_auc']:.4f}")
        t2.metric("Held-Out Sensitivity", f"{m['pos_recall_sensitivity']:.4f}")
        t3.metric("Held-Out Specificity", f"{m['specificity']:.4f}")
        t4.metric("Held-Out Brier Score", f"{m['brier_score']:.4f}")
    else:
        st.info(
            "**Held-Out Test Partition (`SPLIT001` `test`, `N = 153`) Status: LOCKED / Pending Stage `S07` (`EVAL001`).**\n\n"
            "All tables and charts below come dynamically from 5-Fold Train CV (`N = 712`) and Validation (`N = 153`)."
        )

    tab0, tab1, tab2, tab3 = st.tabs(
        [
            "Held-Out Test (`EVAL001`, N=153)",
            "Baselines (8 Models / 6 Families)",
            "Tuning & Calibration (S05)",
            "Global & Local XAI",
        ]
    )
    with tab0:
        if eval_path.exists():
            st.markdown("##### Cross-Partition Generalization Reconciliation (`TAB06_final_test_metrics`)")
            st.dataframe(pd.read_csv(ROOT / "reports/tables/TAB06_final_test_metrics.csv"), width="stretch", hide_index=True)
            c1, c2 = st.columns(2)
            c1.image(str(ROOT / "reports/figures/FIG14_final_confusion_and_roc_pr.png"), width="stretch")
            c2.image(str(ROOT / "reports/figures/FIG15_final_calibration.png"), width="stretch")
            st.markdown("##### Held-Out Subgroup & Descriptive Robustness Checks (`TAB07_subgroup_checks`)")
            st.dataframe(pd.read_csv(ROOT / "reports/tables/TAB07_subgroup_checks.csv"), width="stretch", hide_index=True)
        else:
            st.info("Held-out test confirmation artifacts (`TAB06_final_test_metrics`, `FIG14`–`15`) unlock once `EVAL001` executes.")
    with tab1:
        st.dataframe(pd.read_csv(ROOT / "reports/tables/TAB04_baseline_cv_results.csv"), width="stretch")
        st.dataframe(pd.read_csv(ROOT / "reports/tables/TAB05_baseline_val_results.csv"), width="stretch")
        c1, c2 = st.columns(2)
        c1.image(str(ROOT / "reports/figures/FIG07_baseline_cv_comparison.png"), width="stretch")
        c2.image(str(ROOT / "reports/figures/FIG08_baseline_val_roc_pr.png"), width="stretch")

    with tab2:
        st.dataframe(pd.read_csv(ROOT / "reports/tables/TAB06_tuning_before_after.csv"), width="stretch")
        st.dataframe(pd.read_csv(ROOT / "reports/tables/TAB07_sensitivity_and_calibration.csv"), width="stretch")
        c1, c2 = st.columns(2)
        c1.image(str(ROOT / "reports/figures/FIG09_tuning_before_after.png"), width="stretch")
        c2.image(str(ROOT / "reports/figures/FIG10_cv_calibration_and_sensitivity.png"), width="stretch")

    with tab3:
        st.dataframe(pd.read_csv(ROOT / "reports/tables/TAB08_xai_global_importance.csv"), width="stretch")
        st.image(str(ROOT / "reports/figures/FIG11_shap_global_grouped.png"), width="stretch")
        st.image(str(ROOT / "reports/figures/FIG12_permutation_importance_cv.png"), width="stretch")
        st.image(str(ROOT / "reports/figures/FIG13_local_explanations_cases.png"), width="stretch")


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


def _render_dataset_and_team_view(lang: str, predictor: DenguePredictor) -> None:
    if lang == "bn":
        hero_title = "ডেটাসেট ও ডেঙ্গুওয়াচ AI পরিচিতি"
        notice_text = (
            "⚠ <strong>শিক্ষামূলক ও নন-ক্লিনিক্যাল নোটিশ:</strong> DengueWatch AI একটি পাবলিক গবেষণা জরিপ ডেটাসেটের ওপর ভিত্তি করে "
            "তৈরি শিক্ষামূলক মেশিন লার্নিং প্রোটোটাইপ। এটি কোনো চিকিৎসাসামগ্রী নয় এবং রোগ নির্ণয় বা চিকিৎসার সিদ্ধান্তে ব্যবহারযোগ্য নয়।"
        )
    else:
        hero_title = "Dataset & About DengueWatch AI"
        notice_text = (
            "⚠ <strong>Educational &amp; Non-Clinical Notice:</strong> DengueWatch AI is an educational machine-learning prototype built using a "
            "public research survey dataset. It is not a medical device and must not be used to diagnose, screen, or guide clinical treatment. "
            "Any health concern should be discussed with a qualified healthcare professional."
        )

    st.markdown(
        f"""
        <div class="dw-hero-title">{hero_title}</div>
        <div class="dw-banner-notice">{notice_text}</div>
        """,
        unsafe_allow_html=True,
    )

    c_left, c_right = st.columns(2)
    with c_left:
        st.markdown(
            """
            <div class="dw-info-card">
                <div class="dw-info-card-title">🗄️ Official Dataset Provenance</div>
                <ul>
                    <li><strong>Dataset:</strong> Early Detection of Dengue Infection Using Machine Learning (Bangladesh Survey)</li>
                    <li><strong>Repository:</strong> Mendeley Data (<span class="dw-chip">Version 1</span>)</li>
                    <li><strong>DOI:</strong> <span class="dw-chip">10.17632/t2h5528tc4.1</span> | <strong>Format:</strong> <span class="dw-chip">UTF-8-SIG CSV</span></li>
                    <li><strong>Creators:</strong> Md Niazul Islam Naim &amp; Abir Hasan (Bangladesh Survey Cohort)</li>
                    <li><strong>Predictors:</strong> 22 bilingual features covering demographics, exposure history, fever days &amp; temperature, pain scales (0–10), and 8 early symptoms</li>
                    <li><strong>Target Contract:</strong> <span class="dw-chip">Negative → 0</span> (388), <span class="dw-chip">Positive → 1</span> (630, positive class); N = 1,018</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c_right:
        st.markdown(
            """
            <div class="dw-info-card">
                <div class="dw-info-card-title">⚠️ Key Limitations &amp; Responsible-Use Boundaries</div>
                <ul>
                    <li><strong>Survey Self-Report Cohort:</strong> 1,018 bilingual Google Forms responses (71.12% Dhaka); outcomes are self-reported rather than hospital PCR/NS1 lab records.</li>
                    <li><strong>Survey Recall Association:</strong> Sharp signal on <span class="dw-chip">early_appetite_loss</span> and <span class="dw-chip">early_fatigue</span> reflects retrospective symptom recall associations.</li>
                    <li><strong>Symptom-Only Model Scope:</strong> Calibrated <span class="dw-chip">TUNE-GB</span> scores (threshold <span class="dw-chip">0.40</span>) exclude CBC platelet, WBC, hematocrit, and NS1 assay markers.</li>
                    <li><strong>Non-Clinical Prototype:</strong> Built strictly for CSE431 coursework; never for clinical diagnosis, autonomous triage, or treatment replacement.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    b_left, b_right = st.columns(2)
    with b_left:
        st.markdown(
            """
            <div class="dw-stat-card">
                <div class="dw-stat-head">CLASS DISTRIBUTION (FULL COHORT · N = 1,018)</div>
                <div class="dw-bar">
                    <div style="width: 38.11%; background-color: #059669;"></div>
                    <div style="width: 61.89%; background-color: #ef4444;"></div>
                </div>
                <div class="dw-stat-foot">
                    <span>Negative (0): 388 (38.11%)</span>
                    <span>Positive (1): 630 (61.89%)</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with b_right:
        st.markdown(
            """
            <div class="dw-stat-card">
                <div class="dw-stat-head">STRATIFIED HOLDOUT PARTITION (SPLIT001 · SEED 42)</div>
                <div class="dw-bar">
                    <div style="width: 70.00%; background-color: #0ea5e9;"></div>
                    <div style="width: 15.00%; background-color: #6366f1;"></div>
                    <div style="width: 15.00%; background-color: #f59e0b;"></div>
                </div>
                <div class="dw-stat-foot">
                    <span>Train / 5-Fold CV (70%): 712 rows</span>
                    <span>Val (15%): 153 rows</span>
                    <span>Locked Test (15%): 153 rows</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    part_df = pd.DataFrame(
        [
            {"Partition": "Full Mendeley Survey Dataset", "Total Rows": 1018, "Negative (0)": "388 (38.11%)", "Positive (1)": "630 (61.89%)"},
            {"Partition": "Training / 5-Fold CV Pool (70%)", "Total Rows": 712, "Negative (0)": "272 (38.20%)", "Positive (1)": "440 (61.80%)"},
            {"Partition": "Validation Pool (15%)", "Total Rows": 153, "Negative (0)": "58 (37.91%)", "Positive (1)": "95 (62.09%)"},
            {"Partition": "Locked Held-Out Test Split (15%)", "Total Rows": 153, "Negative (0)": "58 (37.91%)", "Positive (1)": "95 (62.09%)"},
        ]
    )
    st.dataframe(part_df, width="stretch", hide_index=True)

    with st.expander("Verified Dataset Audit Summary", expanded=False):
        t1, t2 = st.tabs(["Audit Tables", "EDA Visuals"])
        with t1:
            st.dataframe(pd.read_csv(ROOT / "reports/tables/TAB01_schema_summary.csv"), width="stretch")
            st.dataframe(pd.read_csv(ROOT / "reports/tables/TAB02_quality_audit.csv"), width="stretch")
            st.dataframe(pd.read_csv(ROOT / "reports/tables/TAB03_fe_ablation.csv"), width="stretch")
        with t2:
            c1, c2 = st.columns(2)
            c1.image(str(ROOT / "reports/figures/FIG01_target_and_demographics.png"), width="stretch")
            c2.image(str(ROOT / "reports/figures/FIG05_symptom_positivity_rates.png"), width="stretch")
            c3, c4 = st.columns(2)
            c3.image(str(ROOT / "reports/figures/FIG03_missingness_and_data_defects.png"), width="stretch")
            c4.image(str(ROOT / "reports/figures/FIG06_fe_ablation_cv.png"), width="stretch")

    st.subheader("Project Team — CSE431 Machine Learning")

    members = [
        ("AN", "Abdur Rahman Nayeem", "232-15-143", "Hyperparameter Tuning & Evaluation Review"),
        ("RM", "Md. Rakib Mondol", "232-15-146", "Explainability (XAI) & Validation"),
        ("JI", "Jahidul Islam", "232-15-258", "Team Lead, Model Fit & App Engineering"),
        ("ST", "Sumaiya Islam Trisha", "232-15-700", "Problem Formulation, EDA & Preprocessing"),
        ("SN", "Sanzida Akter Nupur", "232-15-759", "Presentation Slides & Project Report"),
    ]
    tcols = st.columns(5)
    for col, (initials, name, sid, role) in zip(tcols, members):
        col.markdown(
            f"""
            <div class="dw-team-card">
                <div class="dw-avatar">{initials}</div>
                <div class="dw-member-name">{name}</div>
                <div class="dw-member-id">{sid}</div>
                <div class="dw-member-role">{role}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    eval_path = ROOT / "reports" / "evaluations" / "EVAL001_final_test.json"
    held_out_status = (
        "VERIFIED (EVAL001, N=153, ROC-AUC 0.9955)"
        if eval_path.exists()
        else predictor.card["held_out_test_status"]
    )
    with st.expander("Frozen Pipeline Provenance", expanded=False):
        st.json(
            {
                "model_version": predictor.card["model_version"],
                "tune_id": predictor.card["tune_id"],
                "algorithm": predictor.card["display_name"],
                "feature_set": predictor.card["feature_set"],
                "operating_threshold": predictor.threshold,
                "artifact_sha256_short": predictor.artifact_sha256[:16] + "...",
                "held_out_test_status": held_out_status,
            }
        )


def main() -> None:
    _init_app_state()

    try:
        predictor = load_verified_predictor()
    except Exception as exc:
        st.error(f"Startup Failed Closed — Frozen Pipeline Integrity Error: {exc}")
        st.stop()
        return

    eval_exists = (ROOT / "reports" / "evaluations" / "EVAL001_final_test.json").exists()
    lang_code = st.session_state.get("lang_radio", "en")
    dark_active = bool(st.session_state.get("dark_mode_toggle", st.session_state.get("dark_mode", False)))
    _inject_theme_css(dark_active)

    with st.sidebar:
        st.markdown(
            """
            <div class="dw-brand">
                <div class="dw-brand-icon">🎯</div>
                <div>
                    <div class="dw-brand-title">DengueWatch AI</div>
                    <div class="dw-brand-sub">CSE431 · Fall 2026 · Group 06</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        txt = UI_COPY[lang_code]
        st.markdown(f'<div class="dw-section-label">{txt["workspace_header"]}</div>', unsafe_allow_html=True)

        nav_items = [
            ("home", "🏠", txt["nav_home"]),
            ("screen", "🧪", txt["nav_screen"]),
            ("perf", "📈", txt["nav_perf"]),
            ("safety", "🛡️", txt["nav_safety"]),
            ("team", "👥", txt["nav_team"]),
        ]
        for key_id, icon, label in nav_items:
            is_active = st.session_state.active_view == key_id
            if st.button(
                f"{icon}  {label}",
                key=f"nav_btn_{key_id}",
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state.active_view = key_id
                st.rerun()

        st.markdown(f'<div class="dw-section-label">{txt["appearance_header"]}</div>', unsafe_allow_html=True)
        dark_mode = st.toggle(
            txt["dark_mode_label"],
            value=dark_active,
            key="dark_mode_toggle",
        )
        if dark_mode != dark_active:
            st.session_state.dark_mode = dark_mode
            st.rerun()
        st.session_state.dark_mode = dark_mode

        lang = st.radio(
            "Language / ভাষা",
            ["en", "bn"],
            format_func=lambda k: "English" if k == "en" else "বাংলা",
            horizontal=True,
            key="lang_radio",
        )
        if lang != lang_code:
            st.rerun()
        txt = UI_COPY[lang]

        test_status_text = "Verified (EVAL001)" if eval_exists else "Locked (N=153)"
        st.markdown(
            f"""
            <div class="dw-section-label">{txt["integrity_header"]}</div>
            <div class="dw-integrity-card">
                <div class="dw-integrity-head">
                    <span>FROZEN PIPELINE</span>
                    <span class="dw-sha-badge">● SHA-256 OK</span>
                </div>
                <div class="dw-kv-row"><span class="dw-kv-k">Model ID</span><span class="dw-kv-v">{predictor.card["tune_id"]}</span></div>
                <div class="dw-kv-row"><span class="dw-kv-k">Estimator</span><span class="dw-kv-v">GradientBoosting</span></div>
                <div class="dw-kv-row"><span class="dw-kv-k">Digest</span><span class="dw-kv-v">{predictor.artifact_sha256[:12].upper()}</span></div>
                <div class="dw-kv-row"><span class="dw-kv-k">Threshold</span><span class="dw-kv-v">{predictor.threshold:.2f}</span></div>
                <div class="dw-kv-row"><span class="dw-kv-k">Test Set</span><span class="dw-kv-v">{test_status_text}</span></div>
            </div>
            <div class="dw-warn-card">
                <strong>Notice:</strong> {txt["sidebar_disclaimer"]}
            </div>
            """,
            unsafe_allow_html=True,
        )

    view = st.session_state.active_view
    if view not in ("home", "perf", "team"):
        st.title(txt["app_title"])

    if view == "home":
        _render_home_view(txt, predictor, lang)
    elif view == "screen":
        _render_screening_view(txt, predictor, dark_mode=st.session_state.dark_mode)
    elif view == "perf":
        _render_performance_view()
    elif view == "safety":
        _render_safety_view()
    else:
        _render_dataset_and_team_view(lang, predictor)


if __name__ == "__main__":
    main()
