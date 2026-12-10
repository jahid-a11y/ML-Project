"""Generate CSE431 Group 6 10-topic Widescreen Presentation Deck (STEP-047)."""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from src.data.load_dengue import get_project_root

FOOTER_IDS = "CSE431 Group 6 | IDs: 232-15-143 • 232-15-146 • 232-15-258 • 232-15-700 • 232-15-759"

NAVY = RGBColor(15, 23, 42)       # #0F172A
SLATE_DARK = RGBColor(30, 41, 59) # #1E293B
INDIGO = RGBColor(79, 70, 229)    # #4F46E5
CRIMSON = RGBColor(220, 38, 38)   # #DC2626
EMERALD = RGBColor(5, 150, 105)   # #059669
AMBER = RGBColor(217, 119, 6)     # #D97706
TEXT_DARK = RGBColor(15, 23, 42)
TEXT_MUTED = RGBColor(71, 85, 105)
BG_LIGHT = RGBColor(248, 250, 252)
WHITE = RGBColor(255, 255, 255)
BORDER_GRAY = RGBColor(203, 213, 225)
SOFT_INDIGO = RGBColor(238, 242, 255)
SOFT_AMBER = RGBColor(254, 243, 199)


def _add_bg(slide, color: RGBColor = BG_LIGHT) -> None:
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = color
    bg.line.fill.background()


def _add_header(slide, eyebrow: str, title: str, speaker: str) -> None:
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(1.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = NAVY
    bar.line.fill.background()

    acc = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(1.08), Inches(13.333), Inches(0.05))
    acc.fill.solid()
    acc.fill.fore_color.rgb = INDIGO
    acc.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.55), Inches(0.10), Inches(9.5), Inches(0.90))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = eyebrow.upper()
    p0.font.size = Pt(10)
    p0.font.bold = True
    p0.font.color.rgb = RGBColor(165, 180, 252)

    p1 = tf.add_paragraph()
    p1.text = title
    p1.font.size = Pt(22)
    p1.font.bold = True
    p1.font.color.rgb = WHITE

    # Speaker tag pill on top-right
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(9.95), Inches(0.28), Inches(2.85), Inches(0.50))
    pill.fill.solid()
    pill.fill.fore_color.rgb = SLATE_DARK
    pill.line.color.rgb = INDIGO
    ptf = pill.text_frame
    ptf.word_wrap = True
    pp = ptf.paragraphs[0]
    pp.alignment = PP_ALIGN.CENTER
    pp.text = f"Speaker: {speaker}"
    pp.font.size = Pt(11)
    pp.font.bold = True
    pp.font.color.rgb = WHITE


def _add_footer(slide, slide_num: int, total: int, dark: bool = False) -> None:
    y = Inches(7.05)
    line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(7.00), Inches(12.333), Inches(0.02))
    line.fill.solid()
    line.fill.fore_color.rgb = RGBColor(51, 65, 85) if dark else BORDER_GRAY
    line.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.5), y, Inches(12.333), Inches(0.36))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.text = f"{FOOTER_IDS}   |   Slide {slide_num} / {total}"
    p.font.size = Pt(10)
    p.font.bold = True
    p.font.color.rgb = RGBColor(203, 213, 225) if dark else TEXT_MUTED
    p.alignment = PP_ALIGN.CENTER


def _add_card(
    slide,
    left: float,
    top: float,
    width: float,
    height: float,
    title: str,
    bullets: list[str],
    *,
    accent_color: RGBColor = INDIGO,
    fill_color: RGBColor = WHITE,
    font_size: int = 13,
) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = fill_color
    card.line.color.rgb = BORDER_GRAY

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top + 0.08), Inches(0.08), Inches(height - 0.16))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent_color
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.14), Inches(width - 0.34), Inches(height - 0.24))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(font_size + 2)
    p0.font.bold = True
    p0.font.color.rgb = TEXT_DARK
    p0.space_after = Pt(6)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = TEXT_MUTED
        p.space_after = Pt(5)


def _add_kpi_box(slide, left: float, top: float, width: float, height: float, val: str, label: str, color: RGBColor) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    box.fill.solid()
    box.fill.fore_color.rgb = WHITE
    box.line.color.rgb = color

    tb = slide.shapes.add_textbox(Inches(left + 0.12), Inches(top + 0.12), Inches(width - 0.24), Inches(height - 0.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.alignment = PP_ALIGN.CENTER
    p0.text = val
    p0.font.size = Pt(22)
    p0.font.bold = True
    p0.font.color.rgb = color

    p1 = tf.add_paragraph()
    p1.alignment = PP_ALIGN.CENTER
    p1.text = label
    p1.font.size = Pt(11)
    p1.font.bold = True
    p1.font.color.rgb = TEXT_MUTED


def build_deck() -> Path:
    root = get_project_root()
    out_dir = root / "reports" / "releases" / "COURSE_FINAL"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = root / "reports" / "figures"

    eval_data = json.loads((root / "reports" / "evaluations" / "EVAL001_final_test.json").read_text(encoding="utf-8"))
    m = eval_data["held_out_metrics"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    total_slides = 12

    # ------------------------------------------------------------------
    # Slide 1 (Topic 1): Title Slide + Full Group 6 Names & IDs
    # ------------------------------------------------------------------
    s1 = prs.slides.add_slide(blank)
    _add_bg(s1, NAVY)

    badge = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.75), Inches(0.65), Inches(4.55), Inches(0.45))
    badge.fill.solid()
    badge.fill.fore_color.rgb = INDIGO
    badge.line.fill.background()
    btf = badge.text_frame
    bp = btf.paragraphs[0]
    bp.alignment = PP_ALIGN.CENTER
    bp.text = "CSE431: MACHINE LEARNING  |  HEALTHCARE DOMAIN"
    bp.font.size = Pt(12)
    bp.font.bold = True
    bp.font.color.rgb = WHITE

    ttb = s1.shapes.add_textbox(Inches(0.75), Inches(1.25), Inches(11.8), Inches(1.8))
    ttf = ttb.text_frame
    ttf.word_wrap = True
    tp0 = ttf.paragraphs[0]
    tp0.text = "DengueWatch AI"
    tp0.font.size = Pt(40)
    tp0.font.bold = True
    tp0.font.color.rgb = WHITE

    tp1 = ttf.add_paragraph()
    tp1.text = "An Explainable Machine Learning-Based Dengue Risk Prediction and Clinical Decision Support System"
    tp1.font.size = Pt(20)
    tp1.font.color.rgb = RGBColor(203, 213, 225)
    tp1.space_before = Pt(6)

    tp2 = ttf.add_paragraph()
    tp2.text = "Course Instructor: Shahriar Shakil   •   Group 06   •   Final Defense: Friday, 11 December 2026"
    tp2.font.size = Pt(14)
    tp2.font.bold = True
    tp2.font.color.rgb = RGBColor(165, 180, 252)
    tp2.space_before = Pt(10)

    # 5 Team Cards on Title Slide (Sorted Ascending by Student ID)
    roster = [
        ("Abdur Rahman Nayeem", "232-15-143", "Hyperparameter Tuning &\nEvaluation Review"),
        ("Md. Rakib Mondol", "232-15-146", "Explainability (XAI) &\nValidation Audit"),
        ("Jahidul Islam", "232-15-258", "Team Lead, Model Fit &\nApp Engineering"),
        ("Sumaiya Islam Trisha", "232-15-700", "Problem Formulation,\nEDA & Preprocessing"),
        ("Sanzida Akter Nupur", "232-15-759", "Presentation Slides &\nProject Report"),
    ]
    for i, (name, sid, role) in enumerate(roster):
        x = 0.75 + i * 2.40
        card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(3.85), Inches(2.26), Inches(2.60))
        card.fill.solid()
        card.fill.fore_color.rgb = SLATE_DARK
        card.line.color.rgb = INDIGO
        ctf = card.text_frame
        ctf.word_wrap = True
        cp0 = ctf.paragraphs[0]
        cp0.text = name
        cp0.font.size = Pt(13)
        cp0.font.bold = True
        cp0.font.color.rgb = WHITE
        cp1 = ctf.add_paragraph()
        cp1.text = sid
        cp1.font.size = Pt(13)
        cp1.font.bold = True
        cp1.font.color.rgb = RGBColor(129, 140, 248)
        cp1.space_before = Pt(6)
        cp2 = ctf.add_paragraph()
        cp2.text = role
        cp2.font.size = Pt(11)
        cp2.font.color.rgb = RGBColor(203, 213, 225)
        cp2.space_before = Pt(8)

    _add_footer(s1, 1, total_slides, dark=True)

    # ------------------------------------------------------------------
    # Slide 2 (Topic 2): Industry Problem, Objectives & Proposed Solution
    # ------------------------------------------------------------------
    s2 = prs.slides.add_slide(blank)
    _add_bg(s2)
    _add_header(s2, "Topic 02  •  Healthcare Domain Framing", "Industry Problem, Objectives & Proposed Solution", "Sumaiya Islam Trisha")

    _add_card(
        s2, 0.55, 1.35, 6.0, 2.55,
        "Clinical Triage Bottleneck in Bangladesh",
        [
            "Seasonal dengue surges overwhelm urban outpatient & emergency clinics (Dhaka, Gazipur, Narayanganj).",
            "Early febrile symptoms mimic common viral illnesses prior to NS1/IgM/CBC laboratory confirmation.",
            "Stakeholders: Triage nurses, telemedicine intake staff, community health workers & citizens.",
        ],
        accent_color=CRIMSON,
    )
    _add_card(
        s2, 6.75, 1.35, 6.0, 2.55,
        "Measurable Engineering & Clinical Objectives",
        [
            "Build a strictly zero-leakage mixed-type ML pipeline on N=1,018 raw bilingual survey rows.",
            "Benchmark >=8 core classifiers across >=5 model families with unified clinical metric audit.",
            "Prioritize Dengue Sensitivity (>=95%) & calibrated risk scores with human-readable local XAI.",
        ],
        accent_color=INDIGO,
    )
    _add_card(
        s2, 0.55, 4.10, 12.2, 2.65,
        "Proposed End-to-End Solution (DengueWatch AI)",
        [
            "Fail-closed bilingual pipeline: Deterministic sanitization (DEC001–DEC005) -> 70/15/15 stratified lock (SPLIT001) -> Fold-local preprocessing & TUNE-GB (frozen @ 0.40).",
            "Hybrid Clinical Safety Layer: Pairs statistical ML probability with deterministic WHO warning-sign alerts (early_bleeding, early_abdominal_pain, vomiting >= 3/day).",
            "Public Bilingual Streamlit Cloud Web App: English & বাংলা UI, Light/Dark modes, instant local grouped SHAP charts & SHA-256 verification (Non-Diagnostic Disclaimer enforced).",
        ],
        accent_color=EMERALD,
    )
    _add_footer(s2, 2, total_slides)

    # ------------------------------------------------------------------
    # Slide 3 (Topic 3a): Dataset Description & Sanitization Decisions
    # ------------------------------------------------------------------
    s3 = prs.slides.add_slide(blank)
    _add_bg(s3)
    _add_header(s3, "Topic 03A  •  Dataset & Integrity", "Mendeley Bangladesh Dengue Survey (DS001) & Cleaning", "Sumaiya Islam Trisha")

    _add_kpi_box(s3, 0.55, 1.30, 2.85, 1.05, "1,018", "Total Survey Rows (22 Features)", INDIGO)
    _add_kpi_box(s3, 3.60, 1.30, 2.85, 1.05, "61.89%", "Positive Class (630 Pos / 388 Neg)", CRIMSON)
    _add_kpi_box(s3, 6.65, 1.30, 3.00, 1.05, "712 / 153 / 153", "Locked Stratified Split (Seed 42)", EMERALD)
    _add_kpi_box(s3, 9.85, 1.30, 2.90, 1.05, "0 Duplicates", "Exact & Stripped Duplicate Check", NAVY)

    _add_card(
        s3, 0.55, 2.55, 5.75, 4.20,
        "Zero-Leakage Ingestion & DEC Rules",
        [
            "Source: Mendeley Data v1 (DOI: 10.17632/t2h5528tc4.1, Naim & Hasan). Ingested immutable raw CSV (SHA-256 verified) instead of globally pre-cleaned CSV.",
            "DEC001 (Temperature): Repaired 'Munshiganj' (row 467), implausible '8' F (row 264) & 12 NaNs via [95–108] F clamp + temp_missing_flag + fold-local median imputer.",
            "DEC002 (Districts): Cleaned 296 whitespace/typo entries ('Munsiganj', 'Chadpur', 'Kishorganj') from 28 raw strings into 18 canonical districts + OHE infrequent bucket.",
            "DEC003–005: Preserved valid 'Not sure' 3rd levels, retained natural 61.9/38.1 prevalence & fever_days=0 edge rows.",
        ],
        font_size=12,
    )
    s3.shapes.add_picture(str(fig_dir / "FIG03_missingness_and_data_defects.png"), Inches(6.50), Inches(2.55), width=Inches(6.25))
    _add_footer(s3, 3, total_slides)

    # ------------------------------------------------------------------
    # Slide 4 (Topic 3b): EDA Highlights & Feature Engineering Ablation
    # ------------------------------------------------------------------
    s4 = prs.slides.add_slide(blank)
    _add_bg(s4)
    _add_header(s4, "Topic 03B  •  EDA & Feature Engineering", "Clinical Patterns, Survey Bias & Fold-Local FE Ablation", "Sumaiya Islam Trisha")

    s4.shapes.add_picture(str(fig_dir / "FIG05_symptom_positivity_rates.png"), Inches(0.55), Inches(1.30), width=Inches(6.20))
    _add_card(
        s4, 6.95, 1.30, 5.80, 2.65,
        "Key EDA Findings & Survey Caveats",
        [
            "Constitutional recall separation: early_appetite_loss (84.35% Pos vs 1.81% Neg) & early_fatigue (79.80% vs 0.87%) strongly drive sample separation.",
            "Dhaka skew: 71.12% (724/1,018) records originate in Dhaka; validated robustness without district feature in S05/S07.",
            "Adolescent slice: 23 respondents aged 14–17 (2.26%) logged for post-course ethics boundary.",
        ],
        accent_color=AMBER,
        font_size=12,
    )
    _add_card(
        s4, 6.95, 4.10, 5.80, 2.65,
        "5-Fold CV Ablation: Set A (Base) vs Set B (+5 Domain FE)",
        [
            "Tested 5 clinical features (symptom_burden, high_fever_flag, red_flag_count, pain_mean, fever_temp_interaction) strictly inside Train CV.",
            "Result (TAB03): Set A (36 OHE dims) outperformed Set B (41 dims) with tighter SD: LR 0.9775±0.0082 vs 0.9761±0.0138; RF ROC-AUC 0.9950 vs 0.9942.",
            "Decision (D07): Selected cleaner Set A to maximize clinical parsimony and variance stability.",
        ],
        accent_color=INDIGO,
        font_size=12,
    )
    _add_footer(s4, 4, total_slides)

    # ------------------------------------------------------------------
    # Slide 5 (Topic 4): Model Development — 8 Core Models Across 6 Families
    # ------------------------------------------------------------------
    s5 = prs.slides.add_slide(blank)
    _add_bg(s5)
    _add_header(s5, "Topic 04  •  Model Development", "Eight Core Baselines Across Six Distinct Algorithmic Families", "Jahidul Islam")

    s5.shapes.add_picture(str(fig_dir / "FIG07_baseline_cv_comparison.png"), Inches(0.55), Inches(1.32), width=Inches(7.35))
    _add_card(
        s5, 8.10, 1.32, 4.65, 5.45,
        "6 Families • Mixed-Type Scaling Policy",
        [
            "Linear: Logistic Regression (StandardScaler)",
            "Distance: K-Nearest Neighbors (k=7, Scaled)",
            "Kernel: RBF-SVM (C=1.0, Scaled)",
            "Single Tree: Decision Tree (Unscaled)",
            "Ensembles (3): Random Forest, Extra Trees & Gradient Boosting (Unscaled)",
            "Neural Network: MLP Classifier (Scaled, early_stopping)",
            "Top 5-Fold Train CV (N=712): RF ROC-AUC 0.9950, SVM 0.9947, ET 0.9938, LR 0.9930, GB 0.9918.",
            "Validation Lead (N=153): GB 0.9984, SVM 0.9980, ET 0.9976, RF 0.9967 ROC-AUC.",
        ],
        font_size=12,
    )
    _add_footer(s5, 5, total_slides)

    # ------------------------------------------------------------------
    # Slide 6 (Topic 5): Preregistered Hyperparameter Tuning (S05)
    # ------------------------------------------------------------------
    s6 = prs.slides.add_slide(blank)
    _add_bg(s6)
    _add_header(s6, "Topic 05  •  Hyperparameter Optimization", "Training-Only 5-Fold CV Tuning Across 4 Distinct Families", "Abdur Rahman Nayeem")

    s6.shapes.add_picture(str(fig_dir / "FIG09_tuning_before_after.png"), Inches(0.55), Inches(1.32), width=Inches(6.75))
    _add_card(
        s6, 7.45, 1.32, 5.30, 2.70,
        "4 Preregistered Search Budgets (0 Warnings)",
        [
            "TUNE-SVM (Kernel, 120 Grid): CV AUC 0.9947 -> 0.9959±0.0028 (Val 0.9860).",
            "TUNE-RF (Bagging, 36 Rand): CV AUC 0.9950 -> 0.9953±0.0026 (Val 0.9975).",
            "TUNE-GB (Boosting, 36 Rand): CV AUC 0.9918 -> 0.9951±0.0018 (Val 0.9989, FN=0).",
            "TUNE-MLP (Neural Net, 30 Rand): CV AUC 0.9882 -> 0.9926±0.0050 (Val 0.9840).",
        ],
        accent_color=INDIGO,
        font_size=12,
    )
    _add_card(
        s6, 7.45, 4.18, 5.30, 2.58,
        "Gate G06 Freeze Decision (Pre-Test Lock)",
        [
            "Selected Winner: TUNE-GB (n_estimators=100, lr=0.15, max_depth=2, min_samples_leaf=3, max_features='sqrt', rare geo=3).",
            "Why TUNE-GB? Lowest CV SD (0.0018), highest Val ROC-AUC (0.9989) & PR-AUC (0.9993), native low Brier (0.0127), millisecond SHAP.",
            "Locked Screening Threshold: 0.40 via Train OOF Youden's J (Test split untouched!).",
        ],
        accent_color=EMERALD,
        font_size=12,
    )
    _add_footer(s6, 6, total_slides)

    # ------------------------------------------------------------------
    # Slide 7 (Topic 6): Held-Out Test Confirmation (EVAL001, N=153)
    # ------------------------------------------------------------------
    s7 = prs.slides.add_slide(blank)
    _add_bg(s7)
    _add_header(s7, "Topic 06  •  Model Evaluation & Generalization", f"Single-Shot Held-Out Test Confirmation (EVAL001, N={m['n_samples']})", "Abdur Rahman Nayeem")

    _add_kpi_box(s7, 0.55, 1.28, 2.30, 1.00, f"{m['roc_auc']:.4f}", "Held-Out ROC-AUC", INDIGO)
    _add_kpi_box(s7, 3.00, 1.28, 2.30, 1.00, f"{m['accuracy']*100:.2f}%", f"Accuracy ({m['tp']+m['tn']}/153)", NAVY)
    _add_kpi_box(s7, 5.45, 1.28, 2.30, 1.00, f"{m['pos_recall_sensitivity']*100:.2f}%", f"Sensitivity ({m['tp']}/{m['tp']+m['fn']})", CRIMSON)
    _add_kpi_box(s7, 7.90, 1.28, 2.30, 1.00, f"{m['specificity']*100:.2f}%", f"Specificity ({m['tn']}/{m['tn']+m['fp']})", EMERALD)
    _add_kpi_box(s7, 10.35, 1.28, 2.40, 1.00, f"{m['brier_score']:.4f}", f"Brier (TP={m['tp']},FP={m['fp']},FN={m['fn']},TN={m['tn']})", AMBER)

    s7.shapes.add_picture(str(fig_dir / "FIG14_final_confusion_and_roc_pr.png"), Inches(0.55), Inches(2.42), width=Inches(7.70))
    _add_card(
        s7, 8.40, 2.42, 4.35, 4.38,
        "Bootstrap Uncertainty & Subgroups",
        [
            "CV vs Test Parity: Train CV AUC 0.9951 -> Held-Out Test AUC 0.9955 (Δ = +0.0004, zero overfit).",
            "10k Bootstrap 95% CIs: Accuracy [0.9542, 1.00], Sensitivity [0.9474, 1.00], ROC-AUC [0.9873, 1.00].",
            "Non-Dhaka Test (n=42): 1.0000 ROC-AUC (26/26 Pos, 16/16 Neg) — zero Dhaka collapse.",
            "Female (n=30) & Semi/Rural (n=30): 1.0000 accuracy; Male (n=123): 0.9943 ROC-AUC.",
        ],
        accent_color=INDIGO,
        font_size=11,
    )
    _add_footer(s7, 7, total_slides)

    # ------------------------------------------------------------------
    # Slide 8 (Topic 7): Explainability (SHAP / Permutation / LIME)
    # ------------------------------------------------------------------
    s8 = prs.slides.add_slide(blank)
    _add_bg(s8)
    _add_header(s8, "Topic 07  •  Explainability & XAI Audit", "OHE-Grouped Shapley Explanations & Survey Recall Caveats", "Md. Rakib Mondol")

    s8.shapes.add_picture(str(fig_dir / "FIG11_shap_global_grouped.png"), Inches(0.55), Inches(1.32), width=Inches(6.35))
    _add_card(
        s8, 7.10, 1.32, 5.65, 2.65,
        "Exact OHE-Grouped Additivity & Concordance",
        [
            "TreeExplainer(interventional, probability) aggregated cleanly across all 22 predictors (max Shapley additivity error = 7.87e-09).",
            "Top-5 Global SHAP Drivers: headache_severity (0.1007), early_appetite_loss (0.0993), max_temperature_f (0.0927), muscle_pain (0.0745), retro_orbital_pain (0.0434).",
            "Local cross-check: Strong SHAP–LIME feature direction agreement on TP (#34) and TN (#484).",
        ],
        accent_color=INDIGO,
        font_size=12,
    )
    _add_card(
        s8, 7.10, 4.12, 5.65, 2.65,
        "Critical Recall-Bias & Geographic Sensitivity",
        [
            "Dropping 'district' entirely shifts Train OOF ROC-AUC by only -0.0004 (0.9947 -> 0.9943), confirming symptom rules dominate city lookup.",
            "Recall Caveat: High importance of early_appetite_loss (#2) and early_fatigue (#6) mirrors retrospective questionnaire recall patterns — associative, not standalone causation.",
        ],
        accent_color=CRIMSON,
        font_size=12,
    )
    _add_footer(s8, 8, total_slides)

    # ------------------------------------------------------------------
    # Slide 9 (Topic 8): Working Application & Live Demo Architecture
    # ------------------------------------------------------------------
    s9 = prs.slides.add_slide(blank)
    _add_bg(s9)
    _add_header(s9, "Topic 08  •  Working Bilingual Application", "Live Streamlit Cloud Clinical App & Validation Suite (A01–A14)", "Jahidul Islam")

    _add_card(
        s9, 0.55, 1.35, 6.0, 2.60,
        "Bilingual Public Web Architecture",
        [
            "Hosted on Streamlit Community Cloud (Python 3.14 + lean app/requirements.txt).",
            "Sleek floating ☰ Drawer with 5 views (Overview, Screening, Benchmarks & XAI, Safety, Dataset & Team), Light/Dark Mode toggle, English/বাংলা switch.",
            "Fail-closed startup: Verifies frozen .joblib SHA-256 against model_card.json (24500057...) before serving predictions.",
        ],
        accent_color=INDIGO,
        font_size=12,
    )
    _add_card(
        s9, 6.75, 1.35, 6.0, 2.60,
        "Validation & Zero-Disk Security Matrix (A01–A14)",
        [
            "Strict EN/BN schema checks: rejects 'Munshiganj' / '8'°F / NaN / Inf & extra columns before inference; supports opt-in 'Temp Not Measured' median imputation.",
            "35/35 pytest tests PASS including AppTest UI & Cloud sys.path isolation check.",
            "10-row direct .joblib vs DenguePredictor parity: MAX_ABS_DIFF = 0.0; batch CSV processed 100% in RAM.",
        ],
        accent_color=EMERALD,
        font_size=12,
    )
    _add_card(
        s9, 0.55, 4.12, 12.2, 2.62,
        "Live Demo Script (3 Test Scenarios for Defense)",
        [
            "1. Classic Suspected Preset (104.5°F, severe pains) -> High positive screening score (>0.95) + local Top-10 SHAP explanation chart.",
            "2. Warning-Sign Urgent Preset (bleeding + abdominal pain + vomiting 4/day) -> Deterministic WHO Urgent Alert Banner fires regardless of probability.",
            "3. Error Guardrail + Dark Mode + বাংলা Toggle -> Typing 'Munshiganj' in temperature cleanly blocks execution with actionable bilingual error message.",
        ],
        accent_color=CRIMSON,
        fill_color=SOFT_INDIGO,
        font_size=12,
    )
    _add_footer(s9, 9, total_slides)

    # ------------------------------------------------------------------
    # Slide 10 (Topic 9): Benefits, Error Analysis & Limitations
    # ------------------------------------------------------------------
    s10 = prs.slides.add_slide(blank)
    _add_bg(s10)
    _add_header(s10, "Topic 09  •  Impact, Errors & Scope Limits", "Industry Relevance, Held-Out Error Audit & Safety Boundaries", "Md. Rakib Mondol")

    s10.shapes.add_picture(str(fig_dir / "FIG15_final_calibration.png"), Inches(0.55), Inches(1.35), width=Inches(6.20))
    _add_card(
        s10, 6.95, 1.35, 5.80, 2.60,
        "Held-Out Error Audit (Only 3 / 153 Errors)",
        [
            "FN #559 (P=0.0788): Mild fever (101°F), 0 eye pain — YET had vomiting 3/day! Our deterministic WHO guardrail still flags it urgent for physician review!",
            "FN #854 (P=0.2041): Moderate 102°F fever without bleeding/abdominal pain.",
            "FP #893 (P=0.9704): 102°F, headache 10/10, abdominal pain + vomiting 3/day (acute viral mimic deserving clinical review).",
        ],
        accent_color=AMBER,
        font_size=11,
    )
    _add_card(
        s10, 6.95, 4.10, 5.80, 2.65,
        "Honest Limitations & Future Clinical Path (S08)",
        [
            "Self-reported Google Forms labels without lab PCR/NS1/IgM/platelet markers.",
            "Static N=1,018 cohort (71.12% Dhaka, 23 minors age 14–17) requires IRB clearance & multi-hospital prospective validation before clinical rollout.",
            "Industry benefit: Low-latency pre-lab triage aid under prominent non-diagnostic disclaimer.",
        ],
        accent_color=CRIMSON,
        font_size=11,
    )
    _add_footer(s10, 10, total_slides)

    # ------------------------------------------------------------------
    # Slide 11 (Topic 10a): Individual Team Member Contributions
    # ------------------------------------------------------------------
    s11 = prs.slides.add_slide(blank)
    _add_bg(s11)
    _add_header(s11, "Topic 10A  •  Group 06 Accountability", "Individual Team Member Contributions", "Sanzida Akter Nupur")

    contribs = [
        ("Abdur Rahman Nayeem (232-15-143)", "Hyperparameter Tuning & Evaluation Review", "Executed 4-family CV hyperparameter sweeps, calibration & threshold selection (0.40), G06 freeze & EVAL001 held-out test confirmation.", CRIMSON),
        ("Md. Rakib Mondol (232-15-146)", "Explainability (XAI) & Validation", "Developed OHE-grouped Shapley explainer, Permutation & LIME concordance, recall-bias critique, A01–A14 parity & subgroup checks.", AMBER),
        ("Jahidul Islam (232-15-258)", "Team Lead, Model Fit & App Engineering", "Led Group 06 S01–S07 execution, fitted 8 core baseline models across 6 families, and engineered & deployed the public Streamlit Cloud clinical app.", INDIGO),
        ("Sumaiya Islam Trisha (232-15-700)", "Problem Formulation, EDA & Preprocessing", "Defined healthcare triage problem formulation, audited DS001 data defects (QA-01–10), implemented DEC001–005 cleaners, SPLIT001 lock & FE ablation.", EMERALD),
        ("Sanzida Akter Nupur (232-15-759)", "Presentation Slides & Project Report", "Prepared visualization charts (FIG01–FIG15), assembled the 17-section Overleaf LaTeX/PDF report and designed the 12-slide presentation deck.", NAVY),
    ]
    for idx, (m_name, m_role, m_desc, col) in enumerate(contribs):
        y = 1.32 + idx * 1.10
        _add_card(s11, 0.55, y, 12.2, 0.98, f"{m_name}  —  {m_role}", [m_desc], accent_color=col, font_size=11)

    _add_footer(s11, 11, total_slides)

    # ------------------------------------------------------------------
    # Slide 12 (Topic 10b): Honest AI Usage Declaration (<25%) & Q&A
    # ------------------------------------------------------------------
    s12 = prs.slides.add_slide(blank)
    _add_bg(s12)
    _add_header(s12, "Topic 10B  •  Academic Integrity", "AI Usage Declaration (< 25% Policy) & Defense Readiness", "Sanzida Akter Nupur & Team")

    _add_card(
        s12, 0.55, 1.35, 6.10, 5.40,
        "Strict Compliance Under <25% Course AI Policy (D12)",
        [
            "Tools Disclosed: Antigravity coding assistant used strictly for boilerplate test scaffolding, LaTeX formatting & Streamlit layout templates.",
            "Estimated Substantive Share: ~18–20% (< 25% hard ceiling) across implementation scaffolding.",
            "Human Ownership (>80%): Research framing, Kaggle & Google Colab independent executions, 70/15/15 split lock, WHO red-flag clinical rules, error/bias analysis, live UI testing, report editing & speaker defense.",
            "Verification Audit: Zero hallucinated claims — every metric, SHA-256 hash & figure trace directly to executed scripts and 35/35 passing unit/UI tests.",
        ],
        accent_color=EMERALD,
        font_size=12,
    )
    _add_card(
        s12, 6.85, 1.35, 5.90, 2.75,
        "5-Speaker Presentation & Demo Allocation",
        [
            "Jahidul Islam (258): Team Intro, Baselines & Live App Demo (Slides 1, 5, 9)",
            "Sumaiya Islam Trisha (700): Problem, Dataset, EDA & Preprocessing (Slides 2–4)",
            "Abdur Rahman Nayeem (143): Tuning & EVAL001 Test (Slides 6–7)",
            "Md. Rakib Mondol (146): XAI, Errors & Limitations (Slides 8, 10)",
            "Sanzida Akter Nupur (759): Contributions, AI Log & Summary (Slides 11–12)",
        ],
        accent_color=INDIGO,
        font_size=12,
    )
    _add_card(
        s12, 6.85, 4.25, 5.90, 2.50,
        "Final Repository & Reproducibility Proof",
        [
            "GitHub: github.com/jahid-a11y/ML-Project (frozen TUNE-GB SHA-256: 24500057...)",
            "Live App Ready: Streamlit Community Cloud (app/app.py)",
            "Thank You! Questions & Live Application Demo Welcome.",
        ],
        accent_color=NAVY,
        fill_color=SOFT_AMBER,
        font_size=12,
    )
    _add_footer(s12, 12, total_slides)

    out_path = out_dir / "DengueWatch_Presentation_Group06.pptx"
    prs.save(str(out_path))
    return out_path


if __name__ == "__main__":
    p = build_deck()
    print(f"SAVED_PPTX: {p} ({p.stat().st_size} bytes)")
