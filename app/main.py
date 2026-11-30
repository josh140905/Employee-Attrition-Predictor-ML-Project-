"""
================================================================================
RetainIQ: Modern Enterprise Retention Intelligence & Risk Governance Cockpit
================================================================================
Next-Gen Modern UI for Employee Attrition Prediction & Ethical Workforce Planning
================================================================================
Primary Model:
- Calibrated Age-Excluded Logistic Regression (Platt Scaling CV=5)
- Artifact: models/calibrated_model_day2_age_excluded.pkl
- Explainer: CalibratedAgeExcludedExplainer (SHAP in Calibrated Probability Space)

Design System:
- Clean, executive-grade SaaS cockpit with modern typography, glassmorphism cards,
  and vibrant status pills.
- Navigation:
  1. 🏢 Executive Cockpit & Pulse
  2. 👥 Employee Directory & Risk Explorer
  3. 🔮 What-If Retention Simulator & Live Predictor (Interactive Sandbox)
  4. 📊 Risk Drivers & Demographic Fairness
  5. 💡 Strategic Playbooks & Enterprise Impact
- Responsible AI Governance:
  • Prominent disclosure of age-group sensitivity disparity (ADEA cohort).
  • Strict zero-tolerance policy against adverse employment actions.
  • Probabilities presented as statistical likelihood estimates, not facts.
================================================================================
"""

import sys
from pathlib import Path
from typing import Dict, Any, List, Optional
import io
import json
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Configure project paths
project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.append(str(project_root))

from src.data import load_hr_data, calculate_overview_kpis, get_department_summary, get_job_role_summary
from src.model import (
    generate_employee_risk_scores,
    explain_employee_risk,
    get_primary_calibrated_model,
    get_engine_model,
    engine_threshold,
    prepare_calibrated_features,
    PRIMARY_MODEL_FILENAME,
    DEFAULT_ENGINE,
    ENGINES,
)
from src.explainability import CalibratedAgeExcludedExplainer, clean_feature_name
from src.rf_engine import RandomForestTreeShapExplainer
from src.performance import evaluate_engine
from src.features import DEFAULT_DROP_COLS, prepare_features_and_target, load_raw_data

# -----------------------------------------------------------------------------
# Streamlit Page Configuration
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="RetainIQ Enterprise | Retention Intelligence & AI Risk Cockpit",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -----------------------------------------------------------------------------
# Design system: warm paper canvas, soft rounded cards, one burnt-orange accent.
# Risk tiers use the same warm ramp everywhere (base -> peach -> orange);
# protective / improving signals use a single muted sage.
# -----------------------------------------------------------------------------
COLOR_PRIMARY = "#E8590C"        # action orange
COLOR_PRIMARY_DARK = "#C2410C"
COLOR_PRIMARY_LIGHT = "#FFF1E6"  # peach wash
COLOR_PEACH = "#FDBA8C"
COLOR_NAVY_DARK = "#1C1917"      # ink (kept name for existing references)
COLOR_BG_LIGHT = "#F5F2ED"       # canvas
COLOR_CARD_BG = "#FBFAF8"        # card paper
COLOR_TEXT_MAIN = "#1C1917"
COLOR_TEXT_MUTED = "#78716C"
COLOR_TEXT_FAINT = "#A8A29E"
COLOR_BORDER = "#ECE7E0"

COLOR_RISK_HIGH = "#E8590C"      # action
COLOR_RISK_MED = "#F9A66C"       # peach
COLOR_RISK_LOW = "#D9D1C5"       # base (fills only; never as text)
COLOR_GOOD = "#5B8A6B"           # protective factors, risk reductions (text-safe)

st.markdown(f"""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    /* ---------- canvas & type ---------- */
    html, body, .stApp, [class*="css"], button, input, textarea, select {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
        font-feature-settings: "cv11", "ss01";
        -webkit-font-smoothing: antialiased;
    }}
    .stApp {{
        background:
            radial-gradient(1100px 520px at 0% -10%, rgba(253, 186, 140, 0.20), transparent 60%),
            radial-gradient(900px 480px at 100% 0%, rgba(255, 241, 230, 0.70), transparent 60%),
            {COLOR_BG_LIGHT};
        color: {COLOR_TEXT_MAIN};
    }}
    [data-testid="stHeader"] {{ background: transparent; }}
    [data-testid="stDecoration"] {{ display: none; }}
    .block-container {{
        padding: 1.6rem 2.2rem 4rem;
        max-width: 1440px;
    }}
    h1, h2, h3, h4 {{ color: {COLOR_TEXT_MAIN}; letter-spacing: -0.025em; font-weight: 650; }}
    p, li {{ line-height: 1.6; }}
    code {{
        background: {COLOR_PRIMARY_LIGHT}; color: {COLOR_PRIMARY_DARK};
        border-radius: 6px; padding: 0.05rem 0.35rem; font-size: 0.82em;
    }}

    /* ---------- hero header ---------- */
    .hero {{
        position: relative;
        overflow: hidden;
        background:
            radial-gradient(520px 260px at 92% 10%, rgba(253, 186, 140, 0.55), transparent 70%),
            radial-gradient(380px 220px at 70% 120%, rgba(255, 228, 208, 0.9), transparent 70%),
            {COLOR_CARD_BG};
        border: 1px solid {COLOR_BORDER};
        border-radius: 28px;
        padding: 1.35rem 1.8rem 1.7rem;
        margin-bottom: 1.4rem;
        box-shadow: 0 1px 2px rgba(41, 37, 36, 0.04), 0 18px 40px -24px rgba(194, 65, 12, 0.18);
    }}
    .hero::after {{              /* soft concentric ring, like the reference cards */
        content: ""; position: absolute; right: -90px; bottom: -150px;
        width: 340px; height: 340px; border-radius: 50%;
        border: 34px solid rgba(232, 89, 12, 0.05);
    }}
    .hero-top {{
        display: flex; justify-content: space-between; align-items: center;
        flex-wrap: wrap; gap: 0.8rem; margin-bottom: 1.15rem;
    }}
    .brand {{ display: inline-flex; align-items: center; gap: 0.55rem; font-weight: 650; font-size: 0.95rem; color: {COLOR_TEXT_MAIN}; }}
    .brand-dot {{ width: 14px; height: 14px; border-radius: 50%; background: {COLOR_PRIMARY}; box-shadow: 0 0 0 4px rgba(232, 89, 12, 0.12); }}
    .hero-links {{ display: flex; gap: 1.3rem; font-size: 0.82rem; color: {COLOR_TEXT_MUTED}; flex-wrap: wrap; }}
    .hero-links .accent {{ color: {COLOR_PRIMARY}; font-weight: 600; }}
    .hero-title {{
        font-size: clamp(1.7rem, 2.6vw, 2.35rem); font-weight: 650; letter-spacing: -0.035em;
        line-height: 1.08; color: {COLOR_TEXT_MAIN}; max-width: 760px; position: relative; z-index: 1;
    }}
    .hero-sub {{ margin-top: 0.55rem; font-size: 0.92rem; color: {COLOR_TEXT_MUTED}; max-width: 640px; position: relative; z-index: 1; }}
    .hero-meta {{ display: flex; gap: 2.2rem; margin-top: 1.25rem; flex-wrap: wrap; position: relative; z-index: 1; }}
    .eyebrow, .hero-meta .k {{
        font-size: 0.68rem; font-weight: 600; letter-spacing: 0.09em;
        text-transform: uppercase; color: {COLOR_TEXT_FAINT};
    }}
    .hero-meta .v {{ font-size: 0.9rem; font-weight: 600; color: {COLOR_TEXT_MAIN}; margin-top: 0.15rem; }}

    /* status pills (kept for compatibility) */
    .status-badge-container {{ display: flex; gap: 0.5rem; flex-wrap: wrap; align-items: center; }}
    .status-pill {{
        display: inline-flex; align-items: center; gap: 0.4rem;
        padding: 0.32rem 0.8rem; border-radius: 999px;
        font-size: 0.74rem; font-weight: 600;
        background: #fff; border: 1px solid {COLOR_BORDER}; color: {COLOR_TEXT_MUTED};
    }}
    .status-pill.online {{ color: {COLOR_PRIMARY_DARK}; border-color: rgba(232, 89, 12, 0.25); background: {COLOR_PRIMARY_LIGHT}; }}

    /* ---------- cards (st.container(border=True, key="card_N")) ---------- */
    [class*="st-key-card_"] {{
        background:
            radial-gradient(420px 180px at 100% 0%, rgba(255, 241, 230, 0.85), transparent 70%),
            {COLOR_CARD_BG} !important;
        border: 1px solid {COLOR_BORDER} !important;
        border-radius: 24px !important;
        padding: 1.35rem 1.45rem 1.1rem !important;
        box-shadow: 0 1px 2px rgba(41, 37, 36, 0.035), 0 16px 32px -26px rgba(41, 37, 36, 0.25);
        transition: box-shadow 0.2s ease, transform 0.2s ease;
    }}
    [class*="st-key-card_"]:hover {{ box-shadow: 0 1px 2px rgba(41, 37, 36, 0.04), 0 22px 40px -26px rgba(194, 65, 12, 0.28); }}
    .saas-card {{                 /* self-contained HTML cards */
        background: {COLOR_CARD_BG};
        border: 1px solid {COLOR_BORDER};
        border-radius: 24px;
        padding: 1.35rem 1.45rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 1px 2px rgba(41, 37, 36, 0.035), 0 16px 32px -26px rgba(41, 37, 36, 0.25);
        height: calc(100% - 1.1rem);
    }}
    .saas-card h4 {{ font-size: 1.05rem; margin-top: 0; }}
    .card-header-title {{
        font-size: 1.02rem; font-weight: 650; color: {COLOR_TEXT_MAIN};
        letter-spacing: -0.015em; margin-bottom: 0.15rem;
    }}
    .card-header-sub {{ font-size: 0.82rem; color: {COLOR_TEXT_MUTED}; margin-bottom: 0.6rem; line-height: 1.5; }}

    /* ---------- KPI tiles ---------- */
    .kpi-tile {{
        position: relative; overflow: hidden;
        background: {COLOR_CARD_BG};
        border: 1px solid {COLOR_BORDER};
        border-radius: 24px;
        padding: 1.15rem 1.3rem 1.2rem;
        margin-bottom: 1.1rem;
        box-shadow: 0 1px 2px rgba(41, 37, 36, 0.035), 0 16px 32px -26px rgba(41, 37, 36, 0.25);
        transition: transform 0.2s ease, box-shadow 0.2s ease;
    }}
    .kpi-tile:hover {{ transform: translateY(-2px); }}
    .kpi-tile.danger, .kpi-tile.warning {{
        background:
            radial-gradient(260px 160px at 100% 0%, rgba(253, 186, 140, 0.45), transparent 70%),
            {COLOR_CARD_BG};
    }}
    .kpi-tile-label {{
        font-size: 0.68rem; font-weight: 600; letter-spacing: 0.09em;
        text-transform: uppercase; color: {COLOR_TEXT_FAINT}; margin-bottom: 0.55rem;
    }}
    .kpi-tile.danger .kpi-tile-label::before, .kpi-tile.warning .kpi-tile-label::before {{
        content: ""; display: inline-block; width: 7px; height: 7px; border-radius: 50%;
        background: {COLOR_PRIMARY}; margin-right: 0.45rem; vertical-align: 1px;
    }}
    .kpi-tile.warning .kpi-tile-label::before {{ background: {COLOR_RISK_MED}; }}
    .kpi-tile-val {{
        font-size: 2.15rem; font-weight: 650; color: {COLOR_TEXT_MAIN};
        letter-spacing: -0.04em; line-height: 1.05; margin-bottom: 0.4rem;
    }}
    .kpi-tile-foot {{ font-size: 0.8rem; color: {COLOR_TEXT_MUTED}; }}

    /* ---------- badges ---------- */
    .risk-badge, .badge {{
        display: inline-flex; align-items: center; gap: 0.35rem;
        padding: 0.24rem 0.7rem; border-radius: 999px;
        font-size: 0.7rem; font-weight: 650; letter-spacing: 0.06em; text-transform: uppercase;
    }}
    .risk-badge.high, .badge-high {{ background: {COLOR_PRIMARY}; color: #fff; }}
    .risk-badge.medium, .badge-medium {{ background: #FFE1CB; color: {COLOR_PRIMARY_DARK}; }}
    .risk-badge.low, .badge-low {{ background: #EFEAE3; color: #57534E; }}

    /* ---------- notices ---------- */
    .saas-notice {{
        background: rgba(251, 250, 248, 0.75);
        border: 1px solid {COLOR_BORDER};
        border-radius: 18px;
        padding: 0.85rem 1.15rem 0.85rem 2.3rem;
        margin-bottom: 1.25rem;
        font-size: 0.84rem; color: #57534E; line-height: 1.55;
        position: relative;
    }}
    .saas-notice::before {{
        content: ""; position: absolute; left: 1.05rem; top: 1.15rem;
        width: 7px; height: 7px; border-radius: 50%; background: {COLOR_PRIMARY};
    }}
    .saas-notice strong {{ color: {COLOR_TEXT_MAIN}; }}
    .saas-disparity {{
        background: linear-gradient(135deg, #FFF4EC 0%, #FFFAF6 100%);
        border: 1px solid #F8D9C2;
        border-radius: 18px;
        padding: 1rem 1.25rem;
        margin-bottom: 1.25rem;
        font-size: 0.86rem; color: #7C2D12; line-height: 1.55;
    }}

    /* ---------- SHAP attributions & actions ---------- */
    .attribution-card, .factor-item {{
        padding: 0.65rem 0.9rem; border-radius: 14px; margin-bottom: 0.45rem;
        background: #F4F0EA; font-size: 0.84rem; border: 1px solid transparent;
    }}
    .attribution-card.amplifier, .factor-item.amplifier {{ background: #FFF1E6; border-color: #FBD9BF; color: #7C2D12; }}
    .attribution-card.anchor, .factor-item.anchor {{ background: #EEF4EF; border-color: #D5E5D9; color: #2F5B3E; }}
    .action-pill-box, .action-item {{
        background: #fff; border: 1px solid {COLOR_BORDER}; border-radius: 14px;
        padding: 0.65rem 0.95rem; margin-bottom: 0.45rem; font-size: 0.84rem; color: #44403C;
    }}
    .simulator-delta-box {{
        background: linear-gradient(135deg, #EEF4EF 0%, #F7FAF7 100%);
        border: 1px solid #D5E5D9; border-radius: 22px; padding: 1.35rem; text-align: center;
    }}
    .simulator-delta-box.worse {{ background: linear-gradient(135deg, #FFF1E6 0%, #FFF9F4 100%); border-color: #FBD9BF; }}

    /* ---------- sidebar ---------- */
    [data-testid="stSidebar"] {{
        background: rgba(251, 250, 248, 0.92);
        border-right: 1px solid {COLOR_BORDER};
    }}
    [data-testid="stSidebar"] [role="radiogroup"] {{ gap: 0.2rem; width: 100%; }}
    [data-testid="stSidebar"] [data-testid="stRadioOption"] {{
        padding: 0.55rem 0.85rem; border-radius: 14px; margin: 0; width: 100%;
        border: 1px solid transparent; transition: background 0.15s ease;
    }}
    [data-testid="stSidebar"] [data-testid="stRadioOption"]:hover {{ background: #F1ECE5; }}
    /* hide the radio circle: first div inside the option's content wrapper */
    [data-testid="stSidebar"] [data-testid="stRadioOption"] > div > div:first-child:not([data-testid]) {{ display: none; }}
    [data-testid="stSidebar"] [data-testid="stRadioOption"] p {{ font-size: 0.9rem; color: #57534E; font-weight: 500; }}
    [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] {{
        background: #fff; border-color: {COLOR_BORDER};
        box-shadow: 0 1px 2px rgba(41, 37, 36, 0.06), 0 8px 18px -12px rgba(194, 65, 12, 0.45);
    }}
    [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p {{ color: {COLOR_TEXT_MAIN}; font-weight: 650; }}
    [data-testid="stSidebar"] [data-testid="stRadioOption"][data-selected="true"] p::before {{
        content: ""; display: inline-block; width: 7px; height: 7px; border-radius: 50%;
        background: {COLOR_PRIMARY}; margin-right: 0.55rem; vertical-align: 1px;
    }}
    [data-testid="stSidebar"] hr {{ margin: 0.9rem 0; border-color: {COLOR_BORDER}; }}
    [data-testid="stSidebar"] .eyebrow {{ margin: 0.2rem 0 0.4rem; }}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] {{ font-size: 0.78rem; }}

    /* ---------- controls ---------- */
    .stButton > button, .stDownloadButton > button, .stLinkButton > a {{
        border-radius: 999px !important; font-weight: 600; padding: 0.45rem 1.15rem;
        border: 1px solid {COLOR_BORDER}; background: #fff; color: {COLOR_TEXT_MAIN};
        box-shadow: 0 1px 2px rgba(41, 37, 36, 0.05);
    }}
    .stButton > button:hover, .stDownloadButton > button:hover {{ border-color: {COLOR_PEACH}; color: {COLOR_PRIMARY_DARK}; }}
    [data-testid="stBaseButton-primary"] {{
        background: {COLOR_PRIMARY} !important; color: #fff !important; border-color: {COLOR_PRIMARY} !important;
        box-shadow: 0 6px 16px -8px rgba(232, 89, 12, 0.7) !important;
    }}
    [data-baseweb="select"] > div, [data-baseweb="input"] > div, .stTextInput input, .stNumberInput input {{
        border-radius: 14px !important; background: #fff !important; border-color: {COLOR_BORDER} !important;
    }}
    [data-baseweb="tab-list"] {{ gap: 0.4rem; border-bottom: none !important; }}
    [data-baseweb="tab"] {{
        border-radius: 999px !important; padding: 0.4rem 1rem !important;
        background: #EFEAE3; height: auto !important;
    }}
    [data-baseweb="tab"][aria-selected="true"] {{ background: {COLOR_TEXT_MAIN}; color: #fff; }}
    [data-baseweb="tab"][aria-selected="true"] p {{ color: #fff; }}
    [data-baseweb="tab-highlight"], [data-baseweb="tab-border"] {{ display: none; }}
    [data-testid="stMetric"] {{
        background: #fff; border: 1px solid {COLOR_BORDER}; border-radius: 16px; padding: 0.6rem 0.75rem;
    }}
    [data-testid="stMetricLabel"] p {{ font-size: 0.66rem; text-transform: uppercase; letter-spacing: 0.08em; color: {COLOR_TEXT_FAINT}; }}
    [data-testid="stMetricValue"] {{ font-size: 1.25rem !important; font-weight: 650; letter-spacing: -0.02em; }}
    [data-testid="stMetricValue"] > div {{ white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }}
    [data-testid="stDataFrame"], [data-testid="stTable"] {{ border-radius: 16px; overflow: hidden; border: 1px solid {COLOR_BORDER}; }}
    [data-testid="stAlertContainer"] {{
        border-radius: 18px; border: 1px solid #F8D9C2;
        background: linear-gradient(135deg, #FFF4EC 0%, #FFFAF6 100%) !important;
    }}
    [data-testid="stAlertContainer"] p {{ color: #44403C; font-size: 0.9rem; }}
    [data-testid="stAlertContainer"] strong {{ color: {COLOR_PRIMARY_DARK}; }}
    [data-testid="stAlertContainer"] svg {{ color: {COLOR_PRIMARY}; fill: {COLOR_PRIMARY}; }}
    [data-testid="stExpander"] details {{ border-radius: 16px; border-color: {COLOR_BORDER}; background: {COLOR_CARD_BG}; }}

    ::-webkit-scrollbar {{ width: 8px; height: 8px; }}
    ::-webkit-scrollbar-track {{ background: transparent; }}
    ::-webkit-scrollbar-thumb {{ background: #DDD5CA; border-radius: 8px; }}
    ::-webkit-scrollbar-thumb:hover {{ background: #C9BFB2; }}
</style>
""", unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Data Ingestion & Model Pipeline Caching
# -----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def get_app_data(engine: str = DEFAULT_ENGINE) -> pd.DataFrame:
    raw_df = load_hr_data()
    scored_df = generate_employee_risk_scores(raw_df, engine=engine)
    return scored_df


@st.cache_resource(show_spinner=False)
def get_engine_explainer(engine: str = DEFAULT_ENGINE):
    """SHAP explainer for the selected engine (Kernel SHAP for the calibrated LR,
    exact TreeSHAP for the Random Forest). Both return the same explanation format."""
    raw_df = load_hr_data()
    X_B, _ = prepare_calibrated_features(raw_df)
    if engine == "rf":
        return RandomForestTreeShapExplainer(model=get_engine_model("rf"),
                                             background_data=X_B.sample(300, random_state=42))
    return CalibratedAgeExcludedExplainer(model=get_primary_calibrated_model(), background_data=X_B)


@st.cache_data(show_spinner=False)
def get_cached_employee_explanation(display_id: str, engine: str, _explainer, _data: pd.DataFrame) -> Dict[str, Any]:
    # `engine` is part of the cache key: the explainer itself is not hashed by Streamlit
    emp_data = _data[_data["Employee_Display_ID"] == display_id]
    X_clean, _ = prepare_calibrated_features(emp_data)
    return _explainer.explain_instance(X_clean.iloc[[0]], top_k=4)


@st.cache_data(show_spinner=False)
def get_engine_evaluation(engine: str = DEFAULT_ENGINE) -> Dict[str, Any]:
    """Holdout evaluation (metrics, curves, CIs, subgroup error rates) for an engine."""
    return evaluate_engine(engine)


@st.cache_data(show_spinner=False)
def load_fairness_benchmark(engine: str = DEFAULT_ENGINE) -> Dict[str, Dict[str, str]]:
    """Held-out test FPR/FNR/recall per subgroup for the selected engine at its operating threshold."""
    fallback = {
        "Female": {"FPR": "31.00%", "FNR": "31.25%"},
        "Male": {"FPR": "19.73%", "FNR": "32.26%"},
        "40 and Over": {"FPR": "14.12%", "FNR": "50.00%"},
        "Under 40": {"FPR": "29.63%", "FNR": "22.58%"},
    }
    try:
        subgroups = get_engine_evaluation(engine)["subgroups"]
        return {k: {"FPR": f"{v['fpr'] * 100:.2f}%", "FNR": f"{v['fnr'] * 100:.2f}%",
                    "Recall": f"{v['recall'] * 100:.1f}%"} for k, v in subgroups.items()}
    except Exception:
        return fallback if engine == DEFAULT_ENGINE else {}


@st.cache_data(show_spinner=False)
def get_cached_global_drivers(engine: str, _explainer, top_n: int = 10) -> pd.DataFrame:
    """Compute live global SHAP probability impacts once and cache across sessions."""
    category_map = {
        "OverTime": "Workload",
        "TotalWorkingYears": "Career Stage",
        "JobRole": "Role & Compensation",
        "YearsSinceLastPromotion": "Career Progression",
        "NumCompaniesWorked": "Work History",
        "StockOptionLevel": "Financial Retention",
        "Department": "Organizational",
        "YearsWithManagerRatio": "Management",
        "SatisfactionIndex": "Sentiment",
        "DistanceFromHome": "Workplace Flexibility",
        "BusinessTravel": "Workplace Flexibility",
        "MonthlyIncome": "Role & Compensation",
        "YearsAtCompany": "Career Stage",
        "YearsInCurrentRole": "Career Progression",
        "WorkLifeBalance": "Workload",
        "JobSatisfaction": "Sentiment",
        "EnvironmentSatisfaction": "Sentiment",
    }
    fallback_drivers = pd.DataFrame([
        {"Feature": "Overtime Workload", "Mean_Prob_Impact_%": 4.89, "Category": "Workload"},
        {"Feature": "Total Career Experience", "Mean_Prob_Impact_%": 4.73, "Category": "Career Stage"},
        {"Feature": "Job Role / Title", "Mean_Prob_Impact_%": 4.46, "Category": "Role & Compensation"},
        {"Feature": "Years Since Last Promotion", "Mean_Prob_Impact_%": 3.34, "Category": "Career Progression"},
        {"Feature": "Prior Companies Count", "Mean_Prob_Impact_%": 3.15, "Category": "Work History"},
        {"Feature": "Stock Option Level", "Mean_Prob_Impact_%": 3.02, "Category": "Financial Retention"},
        {"Feature": "Department", "Mean_Prob_Impact_%": 2.98, "Category": "Organizational"},
        {"Feature": "Managerial Stability Ratio", "Mean_Prob_Impact_%": 2.82, "Category": "Management"},
        {"Feature": "Workplace Sentiment Index", "Mean_Prob_Impact_%": 2.36, "Category": "Sentiment"},
        {"Feature": "Commute Distance", "Mean_Prob_Impact_%": 2.19, "Category": "Workplace Flexibility"},
    ])
    try:
        imp_df = _explainer.get_global_importance(top_n=top_n)
        if imp_df.empty:
            return fallback_drivers
        return pd.DataFrame({
            "Feature": imp_df["display_feature"],
            "Mean_Prob_Impact_%": (imp_df["mean_abs_prob_impact"] * 100).round(2),
            "Category": imp_df["raw_feature"].map(category_map).fillna("Workforce Factor"),
        })
    except Exception:
        return fallback_drivers


@st.cache_data(show_spinner=False)
def get_representative_default_profile(_df: pd.DataFrame) -> Dict[str, Any]:
    """Build a neutral baseline employee record from dataset medians and modes."""
    profile: Dict[str, Any] = {}
    for col in _df.columns:
        if pd.api.types.is_numeric_dtype(_df[col]) and not pd.api.types.is_bool_dtype(_df[col]):
            med = _df[col].median()
            profile[col] = int(round(med)) if pd.api.types.is_integer_dtype(_df[col]) else float(med)
        else:
            mode_vals = _df[col].mode()
            profile[col] = mode_vals.iloc[0] if not mode_vals.empty else _df[col].iloc[0]
    return profile


# The engine selector lives in the sidebar (key "scoring_engine"); its value is read here,
# before the data loads, so every page is scored and explained by the chosen engine.
engine = st.session_state.get("scoring_engine", DEFAULT_ENGINE)
engine_info = ENGINES[engine]
op_threshold = engine_threshold(engine)

try:
    data = get_app_data(engine)
    explainer = get_engine_explainer(engine)
    primary_model = get_engine_model(engine)
except Exception as e:
    st.error(f"Platform Initialization Error: {e}")
    st.stop()


# -----------------------------------------------------------------------------
# Modern Plotly Theming Helper
# -----------------------------------------------------------------------------
def format_modern_plotly_chart(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=35, b=20),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#57534E", size=11),
        title_font=dict(size=13, color=COLOR_NAVY_DARK, family="Inter, sans-serif"),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=COLOR_BORDER, font_size=12, font_family="Inter, sans-serif"),
        colorway=[COLOR_PRIMARY, "#1C1917", COLOR_RISK_MED, "#A8A29E", COLOR_GOOD],
        bargap=0.35,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title_text="",
            font=dict(size=11)
        )
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=COLOR_BORDER, tickfont=dict(color="#78716C"),
                     title_font=dict(color="#78716C", size=11))
    fig.update_yaxes(showgrid=True, gridwidth=1, gridcolor="#EFEAE3", zeroline=False, tickfont=dict(color="#78716C"),
                     title_font=dict(color="#78716C", size=11))
    # value labels at the end of bars must not be clipped by the plot area
    fig.update_traces(cliponaxis=False, selector=dict(type="bar"))
    fig.update_layout(margin=dict(l=20, r=48, t=40, b=20))
    return fig


def create_risk_gauge_chart(prob: float, title: str = "Flight Risk Probability", height: int = 240) -> go.Figure:
    """Build a modern semicircular gauge for calibrated attrition probability."""
    prob_pct = prob * 100
    
    if prob_pct >= 25.0:
        bar_color = COLOR_RISK_HIGH
    elif prob_pct >= 16.0:
        bar_color = COLOR_RISK_MED
    else:
        bar_color = "#A8A29E"   # stone: readable on the light track

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob_pct,
        number={"suffix": "%", "valueformat": ".1f", "font": {"size": 30, "color": COLOR_NAVY_DARK, "family": "Inter"}},
        title={"text": title, "font": {"size": 12, "color": COLOR_TEXT_MUTED, "family": "Inter"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#D6CEC2", "tickvals": [0, 16, 25, 50, 100]},
            "bar": {"color": bar_color, "thickness": 0.45},
            "bgcolor": "#F4F0EA",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 16], "color": "rgba(214, 206, 194, 0.35)"},
                {"range": [16, 25], "color": "rgba(249, 166, 108, 0.22)"},
                {"range": [25, 100], "color": "rgba(232, 89, 12, 0.10)"}
            ],
            "threshold": {
                "line": {"color": COLOR_RISK_HIGH, "width": 3},
                "thickness": 0.75,
                "value": 25.0
            }
        }
    ))
    fig.update_layout(
        height=height,
        margin=dict(l=25, r=25, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif")
    )
    return fig




# -----------------------------------------------------------------------------
# Sidebar Navigation & Filter Controls
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown('<div class="brand" style="margin:0.3rem 0 0.15rem;"><span class="brand-dot"></span>RetainIQ</div>'
                '<div class="eyebrow" style="margin:0 0 1rem 1.55rem; text-transform:none; letter-spacing:0; font-size:0.78rem;">'
                'Attrition early-warning</div>', unsafe_allow_html=True)

    page = st.radio(
        label="Navigate",
        options=[
            "Overview",
            "Employee Directory",
            "What-If Simulator",
            "Risk Analysis & Fairness",
            "Model Performance",
            "Strategic Insights"
        ],
        format_func=lambda x: {
            "Overview": "Overview",
            "Employee Directory": "Employee Directory",
            "What-If Simulator": "What-If Simulator",
            "Risk Analysis & Fairness": "Risk & Fairness",
            "Model Performance": "Model Performance",
            "Strategic Insights": "Strategic Playbooks"
        }.get(x, x),
        index=0,
        label_visibility="collapsed"
    )

    st.divider()

    # Global Filters
    st.markdown('<div class="eyebrow">Department</div>', unsafe_allow_html=True)
    dept_options = ["All Departments"] + sorted(data["Department"].unique().tolist())
    selected_dept = st.selectbox(
        label="Filter Department",
        options=dept_options,
        index=0,
        label_visibility="collapsed"
    )

    if selected_dept != "All Departments":
        df_filtered = data[data["Department"] == selected_dept].copy()
    else:
        df_filtered = data.copy()

    current_only = st.toggle(
        "Current staff only",
        value=True,
        help="Exclude historical departures (Attrition = Yes) from active flight risk surveillance and roster."
    )
    if current_only:
        data_risk = data[data["Attrition"] == "No"]
        df_risk = df_filtered[df_filtered["Attrition"] == "No"]
    else:
        data_risk, df_risk = data, df_filtered

    st.caption(f"{len(df_risk):,} employees in scope")

    st.divider()

    # Scoring engine selector (read at the top of the script via st.session_state)
    st.markdown('<div class="eyebrow">Scoring engine</div>', unsafe_allow_html=True)
    st.selectbox(
        "Scoring engine",
        options=list(ENGINES),
        format_func=lambda e: ENGINES[e]["short"] + (" · default" if e == DEFAULT_ENGINE else " · TreeSHAP"),
        key="scoring_engine",
        label_visibility="collapsed",
        help="Logistic Regression is the governed default (best PR-AUC and recall on the holdout). "
             "The Random Forest is the alternative named in the project brief, explained with exact TreeSHAP. "
             "Compare both on the Model Performance page."
    )
    st.caption(f"`{engine_info['artifact']}` · {engine_info['explainer']} · alert at {op_threshold:.0%}")

    st.divider()

    # Responsible AI Directive
    st.markdown('<div class="eyebrow">Responsible use</div>', unsafe_allow_html=True)
    st.caption("Permitted: stay interviews, workload rebalancing, mentorship.")
    st.caption("Never: PIPs, terminations, pay caps, disciplinary action.")


# -----------------------------------------------------------------------------
# Hero header (after the sidebar so it can follow the selected page and engine)
# -----------------------------------------------------------------------------
PAGE_COPY = {
    "Overview": ("Know who might leave, and why.",
                 "Out-of-sample attrition risk for every employee, explained factor by factor for supportive HR conversations."),
    "Employee Directory": ("Every employee, one honest risk score.",
                           "Search the roster and open a dossier with SHAP risk drivers and suggested supportive actions."),
    "What-If Simulator": ("Test a retention lever before you pull it.",
                          "See how overtime, pay, promotion or flexibility would shift the model's estimate."),
    "Risk Analysis & Fairness": ("Where risk concentrates, and who the model misses.",
                                 "Risk by role, workload and sentiment, with error rates audited by age and gender."),
    "Model Performance": ("Measured on employees the model never saw.",
                          "Logistic Regression vs Random Forest on the frozen 294-employee holdout: recall and F1 first."),
    "Strategic Insights": ("From drivers to retention playbooks.",
                           "Company-wide SHAP drivers and the supportive actions that follow from them."),
}
hero_title, hero_sub = PAGE_COPY.get(page, ("RetainIQ", ""))
scope_label = selected_dept if selected_dept != "All Departments" else "All departments"
st.markdown(f"""
<div class="hero">
    <div class="hero-top">
        <span class="brand"><span class="brand-dot"></span>RetainIQ</span>
        <span class="hero-links">
            <span>Attrition early-warning</span>
            <span>SHAP explained</span>
            <span class="accent">{engine_info["short"]} engine</span>
        </span>
    </div>
    <div class="hero-title">{hero_title}</div>
    <div class="hero-sub">{hero_sub}</div>
    <div class="hero-meta">
        <div><div class="k">Scope</div><div class="v">{scope_label} · {len(df_risk):,} employees</div></div>
        <div><div class="k">Engine</div><div class="v">{engine_info["label"]}</div></div>
        <div><div class="k">Alert threshold</div><div class="v">{op_threshold:.0%}</div></div>
        <div><div class="k">Inputs</div><div class="v">32 · no Age, Gender, Marital status</div></div>
    </div>
</div>
""", unsafe_allow_html=True)


# =============================================================================
# PAGE 1: EXECUTIVE COCKPIT & PULSE
# =============================================================================
if page == "Overview":
    dept_suffix = f" for **{selected_dept}**" if selected_dept != "All Departments" else " across Organization"
    
    # Governance Notice Banner
    st.markdown(f"""
    <div class="saas-notice">
        <strong>Decision support, not decisions:</strong> RetainIQ risk scores are 
        <strong>statistical probability estimates</strong> based on enterprise patterns, not deterministic assessments of intent. 
        Live predictions come from the selected engine (<code>{engine_info['artifact']}</code>); every employee is scored by a model that never trained on them. 
        <strong>Strict Zero-Adverse-Action Policy:</strong> Outputs are restricted solely to voluntary supportive retention initiatives. Never use for disciplinary actions or terminations.
    </div>
    """, unsafe_allow_html=True)
    
    # KPI Row
    total_count = len(df_risk)
    high_risk_count = int((df_risk["Risk_Level"] == "High").sum())
    high_risk_pct = (high_risk_count / total_count * 100) if total_count > 0 else 0.0

    med_risk_count = int((df_risk["Risk_Level"] == "Medium").sum())
    med_risk_pct = (med_risk_count / total_count * 100) if total_count > 0 else 0.0

    past_attritions = int((df_filtered["Attrition"] == "Yes").sum())
    hist_turnover_pct = (past_attritions / len(df_filtered) * 100) if len(df_filtered) > 0 else 0.0

    total_cost_exposure = df_risk[df_risk["Risk_Level"] == "High"]["Replacement_Cost_At_Risk"].sum()
    cost_display = f"${total_cost_exposure / 1e6:.2f}M" if total_cost_exposure >= 1e6 else f"${total_cost_exposure / 1e3:.0f}K"
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="kpi-tile">
            <div class="kpi-tile-label">Active Evaluated Staff</div>
            <div class="kpi-tile-val">{total_count:,}</div>
            <div class="kpi-tile-foot">{"Active staff" if current_only else "All employee records"}</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="kpi-tile">
            <div class="kpi-tile-label">Historical Turnover</div>
            <div class="kpi-tile-val">{hist_turnover_pct:.1f}%</div>
            <div class="kpi-tile-foot">{past_attritions:,} documented departures</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="kpi-tile danger">
            <div class="kpi-tile-label">High Flight Risk (≥25%)</div>
            <div class="kpi-tile-val" style="color: {COLOR_RISK_HIGH};">{high_risk_count:,}</div>
            <div class="kpi-tile-foot">{high_risk_pct:.1f}% of active cohort</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="kpi-tile warning">
            <div class="kpi-tile-label">Replacement Exposure</div>
            <div class="kpi-tile-val">{cost_display}</div>
            <div class="kpi-tile-foot">Benchmark assumption (1.5x base)</div>
        </div>
        """, unsafe_allow_html=True)
        
    # Interactive Executive Alert
    if high_risk_count > 0:
        st.markdown(f"""
        <div class="saas-disparity">
            <strong>Retention Surveillance Alert:</strong> <strong>{high_risk_count} employees ({high_risk_pct:.1f}%)</strong> exceed the acute flight risk threshold (≥ 25.0% probability). 
            An additional <strong>{med_risk_count} staff ({med_risk_pct:.1f}%)</strong> fall into elevated alert status (16.0%–25.0%). 
            Early supportive dialogues and workload caps yield immediate protective stabilization.
        </div>
        """, unsafe_allow_html=True)

    # Visual Charts
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        with st.container(border=True, key="card_1"):
            st.markdown('<div class="card-header-title">Department Flight Risk Distribution</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-header-sub">Calibrated risk tier composition across enterprise divisions</div>', unsafe_allow_html=True)
        
            dept_risk = df_risk.groupby(["Department", "Risk_Level"]).size().unstack(fill_value=0).reset_index()
            for col in ["Low", "Medium", "High"]:
                if col not in dept_risk.columns:
                    dept_risk[col] = 0
                
            fig_dept = px.bar(
                dept_risk,
                x="Department",
                y=["Low", "Medium", "High"],
                color_discrete_map={"Low": COLOR_RISK_LOW, "Medium": COLOR_RISK_MED, "High": COLOR_RISK_HIGH},
                barmode="stack",
                height=310
            )
            fig_dept = format_modern_plotly_chart(fig_dept)
            fig_dept.update_layout(yaxis_title="Employees", xaxis_title="")
            st.plotly_chart(fig_dept, width="stretch")
        
    with col_c2:
        with st.container(border=True, key="card_2"):
            st.markdown('<div class="card-header-title">Historical Baseline vs. Predicted High Risk</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-header-sub">Comparing historical attrition rates against forward-looking predicted flight risk</div>', unsafe_allow_html=True)
        
            dept_comp = df_filtered.groupby("Department").agg(
                Headcount=("EmployeeNumber", "count"),
                Historical_Rate=("Attrition", lambda x: (x == "Yes").mean() * 100)
            ).reset_index().merge(
                df_risk.groupby("Department").agg(
                    Predicted_High_Risk=("Risk_Level", lambda x: (x == "High").mean() * 100)
                ).reset_index(),
                on="Department", how="left"
            ).fillna({"Predicted_High_Risk": 0.0})
        
            fig_comp = go.Figure()
            fig_comp.add_trace(go.Bar(
                name="Historical Turnover %",
                x=dept_comp["Department"],
                y=dept_comp["Historical_Rate"],
                marker_color=COLOR_NAVY_DARK
            ))
            fig_comp.add_trace(go.Bar(
                name="Current High-Risk %",
                x=dept_comp["Department"],
                y=dept_comp["Predicted_High_Risk"],
                marker_color=COLOR_RISK_HIGH
            ))
            fig_comp = format_modern_plotly_chart(fig_comp)
            fig_comp.update_layout(barmode="group", yaxis_title="Percentage (%)", xaxis_title="")
            st.plotly_chart(fig_comp, width="stretch")
        
    # Department Summary Table & Export
    with st.container(border=True, key="card_3"):
        tc1, tc2 = st.columns([3, 1])
        with tc1:
            st.markdown('<div class="card-header-title">Division Retention & Risk Breakdown</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-header-sub">Consolidated department metrics, turnover baseline, and high-risk headcount</div>', unsafe_allow_html=True)
        with tc2:
            # Export CSV Button
            high_risk_export = df_risk[df_risk["Risk_Level"] == "High"][[
                "Employee_Display_ID", "Department", "JobRole", "MonthlyIncome", "YearsAtCompany",
                "OverTime", "Flight_Risk_Score", "Risk_Level"
            ]]
            csv_buffer = io.StringIO()
            high_risk_export.to_csv(csv_buffer, index=False)
            st.download_button(
                label="📥 Export High-Risk Roster (CSV)",
                data=csv_buffer.getvalue(),
                file_name="retainiq_high_risk_cohort.csv",
                mime="text/csv",
                use_container_width=True
            )
        
        dept_tbl = df_risk.groupby("Department").agg(
            Total_Headcount=("EmployeeNumber", "count"),
            High_Risk_Count=("Risk_Level", lambda x: (x == "High").sum()),
            Elevated_Alert_Count=("Risk_Level", lambda x: (x == "Medium").sum()),
            Avg_Monthly_Salary=("MonthlyIncome", "mean"),
            Avg_Tenure_Years=("YearsAtCompany", "mean")
        ).reset_index().merge(
            df_filtered.groupby("Department").agg(
                All_Records=("EmployeeNumber", "count"),
                Past_Attrition_Count=("Attrition", lambda x: (x == "Yes").sum())
            ).reset_index(),
            on="Department", how="left"
        )

        dept_tbl["High_Risk_%"] = (dept_tbl["High_Risk_Count"] / dept_tbl["Total_Headcount"] * 100).round(1)
        dept_tbl["Past_Turnover_%"] = (dept_tbl["Past_Attrition_Count"] / dept_tbl["All_Records"] * 100).round(1)
        dept_tbl["Avg_Monthly_Salary"] = dept_tbl["Avg_Monthly_Salary"].apply(lambda v: f"${int(v):,}")
        dept_tbl["Avg_Tenure_Years"] = dept_tbl["Avg_Tenure_Years"].round(1).astype(str) + " yrs"
    
        disp_tbl = dept_tbl[[
            "Department", "Total_Headcount", "High_Risk_Count", "High_Risk_%", "Elevated_Alert_Count",
            "Past_Attrition_Count", "Past_Turnover_%", "Avg_Monthly_Salary", "Avg_Tenure_Years"
        ]].rename(columns={
            "Total_Headcount": "Headcount",
            "High_Risk_Count": "High Risk Staff",
            "High_Risk_%": "High Risk %",
            "Elevated_Alert_Count": "Medium Risk Staff",
            "Past_Attrition_Count": "Past Departures",
            "Past_Turnover_%": "Historical Rate %",
            "Avg_Monthly_Salary": "Avg Salary",
            "Avg_Tenure_Years": "Avg Tenure"
        })
        st.dataframe(disp_tbl, width="stretch", hide_index=True)


# =============================================================================
# PAGE 2: EMPLOYEE DIRECTORY & DEEP-DIVE DOSSIER
# =============================================================================
elif page == "Employee Directory":
    st.markdown('<div class="saas-notice"><strong>Interpretation Protocol:</strong> Risk scores are statistical predictions to guide supportive conversations (stay interviews, career mapping). Prohibited from punitive use.</div>', unsafe_allow_html=True)
    
    # Search and Multi-Criteria Filtering
    fc1, fc2, fc3, fc4, fc5 = st.columns([1.8, 1, 1, 1, 1])
    with fc1:
        search_query = st.text_input(
            "Search",
            placeholder="🔍 Search Employee ID, Role, or Department...",
            label_visibility="collapsed"
        ).strip().lower()
    with fc2:
        dept_f = st.selectbox(
            "Filter Department",
            options=["All Departments"] + sorted(data["Department"].unique().tolist()),
            index=0,
            label_visibility="collapsed"
        )
    with fc3:
        role_f = st.selectbox(
            "Filter Role",
            options=["All Job Roles"] + sorted(data["JobRole"].unique().tolist()),
            index=0,
            label_visibility="collapsed"
        )
    with fc4:
        risk_f = st.selectbox(
            "Filter Risk",
            options=["All Risk Tiers", "High (≥25%)", "Medium (16–25%)", "Low (<16%)"],
            index=0,
            label_visibility="collapsed"
        )
    with fc5:
        ot_f = st.selectbox(
            "Filter OverTime",
            options=["All Hours", "Overtime Only", "Standard Hours"],
            index=0,
            label_visibility="collapsed"
        )
        
    roster_df = data_risk.copy()
    if search_query:
        roster_df = roster_df[
            roster_df["Employee_Display_ID"].str.lower().str.contains(search_query) |
            roster_df["JobRole"].str.lower().str.contains(search_query) |
            roster_df["Department"].str.lower().str.contains(search_query)
        ]
    if dept_f != "All Departments":
        roster_df = roster_df[roster_df["Department"] == dept_f]
    if role_f != "All Job Roles":
        roster_df = roster_df[roster_df["JobRole"] == role_f]
    if risk_f == "High (≥25%)":
        roster_df = roster_df[roster_df["Risk_Level"] == "High"]
    elif risk_f == "Medium (16–25%)":
        roster_df = roster_df[roster_df["Risk_Level"] == "Medium"]
    elif risk_f == "Low (<16%)":
        roster_df = roster_df[roster_df["Risk_Level"] == "Low"]
    if ot_f == "Overtime Only":
        roster_df = roster_df[roster_df["OverTime"] == "Yes"]
    elif ot_f == "Standard Hours":
        roster_df = roster_df[roster_df["OverTime"] == "No"]
        
    st.caption(f"Displaying **{len(roster_df):,}** matching personnel profiles")
    
    if len(roster_df) == 0:
        st.info("No matching employee records found. Adjust your filters above.")
    else:
        # Split Layout: Left Roster + Right Profile Dossier
        col_list, col_detail = st.columns([3, 2.3])
        
        with col_list:
            with st.container(border=True, key="card_4"):
                st.markdown('<div class="card-header-title">Workforce Risk Roster</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-header-sub">Sortable directory with calibrated flight risk probabilities</div>', unsafe_allow_html=True)
            
                disp_roster = roster_df[[
                    "Employee_Display_ID", "JobRole", "Department", "MonthlyIncome",
                    "YearsAtCompany", "OverTime", "Risk_Level", "Flight_Risk_Score"
                ]].copy()
            
                disp_roster["MonthlyIncome"] = disp_roster["MonthlyIncome"].apply(lambda v: f"${int(v):,}")
                disp_roster["YearsAtCompany"] = disp_roster["YearsAtCompany"].astype(str) + " yrs"
                disp_roster["Flight_Risk_Score"] = disp_roster["Flight_Risk_Score"].astype(str) + "%"
                disp_roster = disp_roster.rename(columns={
                    "Employee_Display_ID": "ID",
                    "JobRole": "Role",
                    "Department": "Department",
                    "MonthlyIncome": "Salary",
                    "YearsAtCompany": "Tenure",
                    "OverTime": "Overtime",
                    "Risk_Level": "Risk Tier",
                    "Flight_Risk_Score": "Calibrated Risk"
                })
                st.dataframe(disp_roster, height=520, width="stretch", hide_index=True)
            
        with col_detail:
            with st.container(border=True, key="card_5"):
                st.markdown('<div class="card-header-title">Individual Risk Dossier & SHAP Attribution</div>', unsafe_allow_html=True)
                st.markdown('<div class="card-header-sub">Instance-level factor breakdown in calibrated probability space</div>', unsafe_allow_html=True)
            
                emp_choices = roster_df["Employee_Display_ID"] + " - " + roster_df["JobRole"]
                selected_choice = st.selectbox(
                    "Select Employee to Inspect",
                    options=emp_choices.tolist(),
                    index=0,
                    label_visibility="collapsed"
                )
                selected_id = selected_choice.split(" - ")[0]
                selected_emp = data[data["Employee_Display_ID"] == selected_id].iloc[0]
            
                # Fetch SHAP attributions and prescriptive recommendations
                exp_res = get_cached_employee_explanation(selected_id, engine, explainer, data)
                rule_actions = explain_employee_risk(selected_emp, data)
            
                # Gauge Visualization
                gauge_fig = create_risk_gauge_chart(selected_emp["Calibrated_Probability"], title=f"Calibrated Risk: {selected_emp['Employee_Display_ID']}", height=200)
                st.plotly_chart(gauge_fig, width="stretch")
            
                # Quick Stats Strip
                q1, q2, q3, q4 = st.columns(4)
                q1.metric("Salary", f"${int(selected_emp['MonthlyIncome']):,}")
                q2.metric("Tenure", f"{int(selected_emp['YearsAtCompany'])} yrs")
                q3.metric("Overtime", f"{selected_emp['OverTime']}")
                q4.metric("Satisfaction", f"{selected_emp.get('JobSatisfaction_Name', 'Level ' + str(selected_emp.get('JobSatisfaction', 3)))}")
            
                st.divider()
            
                # SHAP Attribution Bars
                st.markdown("**Model Attribution Breakdown (Probability Impact)**")
                st.caption(f"Baseline Expected Probability: **{exp_res['base_value_probability']*100:.1f}%**")
            
                if exp_res["top_risk_amplifiers"]:
                    st.markdown("<div class='eyebrow' style='color:#C2410C; margin:0.3rem 0 0.35rem;'>Risk amplifiers · pushing probability up</div>", unsafe_allow_html=True)
                    for f in exp_res["top_risk_amplifiers"]:
                        st.markdown(f"""
                        <div class="attribution-card amplifier">
                            <div style="font-weight:700;">+{f['impact_pct_points']:.1f}% — {f['feature']}</div>
                            <div style="font-size:0.77rem; opacity:0.85;">Current Value: <code>{f['feature_value']}</code></div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                if exp_res["top_protective_anchors"]:
                    st.markdown("<div class='eyebrow' style='color:#5B8A6B; margin:0.7rem 0 0.35rem;'>Protective anchors · pulling probability down</div>", unsafe_allow_html=True)
                    for f in exp_res["top_protective_anchors"]:
                        st.markdown(f"""
                        <div class="attribution-card anchor">
                            <div style="font-weight:700;">{f['impact_pct_points']:.1f}% — {f['feature']}</div>
                            <div style="font-size:0.77rem; opacity:0.85;">Current Value: <code>{f['feature_value']}</code></div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                st.markdown("<div class='eyebrow' style='margin:0.8rem 0 0.35rem;'>Recommended supportive interventions</div>", unsafe_allow_html=True)
                for act in rule_actions["recommended_actions"]:
                    st.markdown(f'<div class="action-pill-box">✓ {act}</div>', unsafe_allow_html=True)
                


# =============================================================================
# PAGE 3: WHAT-IF RETENTION SIMULATOR & LIVE PREDICTOR (INTERACTIVE SANDBOX)
# =============================================================================
elif page == "What-If Simulator":
    st.markdown('<div class="saas-notice"><strong>Interactive Retention Sandbox:</strong> Test proactive HR interventions in real-time. Modify workload, compensation, and satisfaction levers to project calibrated probability shifts and quantify protected replacement capital.</div>', unsafe_allow_html=True)
    
    sim_tab1, sim_tab2 = st.tabs(["👤 Simulate on Existing Employee", "✨ Custom Personnel Predictor"])
    
    # -------------------------------------------------------------
    # TAB 1: Existing Employee Simulation
    # -------------------------------------------------------------
    with sim_tab1:
        with st.container(border=True, key="card_6"):
            st.markdown('<div class="card-header-title">Select Employee & Test Retention Levers</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-header-sub">Adjust retention policies to simulate live probability reduction</div>', unsafe_allow_html=True)
        
            sim_choices = data_risk["Employee_Display_ID"] + " - " + data_risk["JobRole"] + " (" + data_risk["Department"] + ")"
            sim_selected = st.selectbox("Select Target Employee to Test:", sim_choices.tolist(), index=0)
            sim_id = sim_selected.split(" - ")[0]
            base_emp = data_risk[data_risk["Employee_Display_ID"] == sim_id].iloc[0].to_dict()
        
            # Calculate raw model baseline (for counterfactual delta) & anchor displayed baseline to Directory honest score
            base_df = pd.DataFrame([base_emp])
            X_base, _ = prepare_calibrated_features(base_df)
            raw_base_prob = float(primary_model.predict_proba(X_base)[0, 1])
            base_prob = float(base_emp.get("Calibrated_Probability", raw_base_prob))
            base_prob_pct = base_prob * 100
        
            st.divider()
        
            col_levers, col_output = st.columns([1.4, 1.6])
        
            with col_levers:
                st.markdown("**Retention Levers (Adjust to Test Impact):**")
            
                # 1. Overtime Toggle
                orig_ot = base_emp.get("OverTime", "No")
                sim_ot = st.radio(
                    "Overtime Schedule:",
                    options=["Yes", "No"],
                    index=0 if orig_ot == "Yes" else 1,
                    horizontal=True,
                    help="Overtime is the #1 single turnover driver, multiplying historical risk by 2.92x."
                )
            
                # 2. Compensation Increase %
                sim_hike = st.slider(
                    "Simulated Salary Increase / Adjustment (%):",
                    min_value=0,
                    max_value=40,
                    value=0,
                    step=5,
                    format="+%d%%"
                )
            
                # 3. Promotion Refresh
                orig_promo_years = int(base_emp.get("YearsSinceLastPromotion", 0))
                sim_promo = st.checkbox(
                    f"Grant Promotion / Role Upgrade (Currently {orig_promo_years} yrs in role)",
                    value=False,
                    help="Resets 'Years Since Last Promotion' to 0 and recalculates tenure promotion stagnation ratio."
                )
            
                # 4. Work-Life Balance Rating
                orig_wlb = int(base_emp.get("WorkLifeBalance", 3))
                sim_wlb = st.select_slider(
                    "Work-Life Balance Rating:",
                    options=[1, 2, 3, 4],
                    value=orig_wlb,
                    format_func=lambda x: {1: "1 - Bad", 2: "2 - Poor", 3: "3 - Good", 4: "4 - Excellent"}.get(x, str(x))
                )
            
                # 5. Job Satisfaction Rating
                orig_js = int(base_emp.get("JobSatisfaction", 3))
                sim_js = st.select_slider(
                    "Job Satisfaction Rating:",
                    options=[1, 2, 3, 4],
                    value=orig_js,
                    format_func=lambda x: {1: "1 - Low", 2: "2 - Medium", 3: "3 - High", 4: "4 - Very High"}.get(x, str(x))
                )
            
                # 6. Commute Distance / Remote Flex
                orig_dist = int(base_emp.get("DistanceFromHome", 10))
                sim_dist = st.slider(
                    "Commute Distance (Miles):",
                    min_value=1,
                    max_value=35,
                    value=orig_dist,
                    help="Lowering distance simulates hybrid or remote work flexibility."
                )
            
            with col_output:
                # Construct modified profile
                sim_emp = base_emp.copy()
                sim_emp["OverTime"] = sim_ot
                sim_emp["WorkLifeBalance"] = sim_wlb
                sim_emp["JobSatisfaction"] = sim_js
                sim_emp["DistanceFromHome"] = sim_dist
            
                if sim_hike > 0:
                    sim_emp["MonthlyIncome"] = int(base_emp["MonthlyIncome"] * (1 + sim_hike / 100))
                    sim_emp["PercentSalaryHike"] = min(30, int(base_emp.get("PercentSalaryHike", 15) + sim_hike))
                
                if sim_promo:
                    sim_emp["YearsSinceLastPromotion"] = 0
                    sim_emp["JobLevel"] = min(5, int(base_emp.get("JobLevel", 1)) + 1)
                
                # Run model prediction on modified profile and apply counterfactual delta to honest baseline
                sim_df = pd.DataFrame([sim_emp])
                X_sim, _ = prepare_calibrated_features(sim_df)
                raw_sim_prob = float(primary_model.predict_proba(X_sim)[0, 1])
            
                model_delta = raw_sim_prob - raw_base_prob
                sim_prob = float(np.clip(base_prob + model_delta, 0.0, 1.0))
                sim_prob_pct = sim_prob * 100
            
                delta_prob_pct = sim_prob_pct - base_prob_pct
            
                # Dual Gauge Visual
                gc1, gc2 = st.columns(2)
                with gc1:
                    g_base = create_risk_gauge_chart(base_prob, title="Baseline Risk", height=180)
                    st.plotly_chart(g_base, width="stretch")
                with gc2:
                    g_sim = create_risk_gauge_chart(sim_prob, title="Post-Intervention", height=180)
                    st.plotly_chart(g_sim, width="stretch")
                
                # Delta Calculation & Financial Savings Projection
                orig_salary = base_emp.get("MonthlyIncome", 5000)
                replacement_cost = orig_salary * 18
                prob_reduction_ratio = max(0.0, (base_prob - sim_prob) / (base_prob + 1e-6))
                protected_capital = replacement_cost * (base_prob - sim_prob) if delta_prob_pct < 0 else 0.0
            
                delta_class = "worse" if delta_prob_pct > 0 else ""
                delta_symbol = "🔺 +" if delta_prob_pct > 0 else "⬇️ "
            
                st.markdown(f"""
                <div class="simulator-delta-box {delta_class}">
                    <div style="font-size: 0.8rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: {COLOR_NAVY_DARK};">
                        Projected Risk Probability Delta
                    </div>
                    <div style="font-size: 2.3rem; font-weight: 800; color: {COLOR_RISK_HIGH if delta_prob_pct > 0 else COLOR_GOOD}; margin: 0.2rem 0;">
                        {delta_symbol}{abs(delta_prob_pct):.1f}%
                    </div>
                    <div style="font-size: 0.88rem; color: {COLOR_TEXT_MAIN};">
                        Calibrated Risk shifted from <strong>{base_prob_pct:.1f}%</strong> ➔ <strong>{sim_prob_pct:.1f}%</strong>
                    </div>
                    {f'''<div style="margin-top: 0.75rem; padding-top: 0.75rem; border-top: 1px dashed #D6CEC2; font-size: 0.85rem; color: #5B8A6B; font-weight: 600;">
                        💵 Estimated Replacement Exposure Safeguarded: ~${protected_capital:,.0f}
                    </div>''' if protected_capital > 0 else ''}
                </div>
                """, unsafe_allow_html=True)
            

    # -------------------------------------------------------------
    # TAB 2: Custom Profile Predictor
    # -------------------------------------------------------------
    with sim_tab2:
        with st.container(border=True, key="card_7"):
            st.markdown('<div class="card-header-title">Hypothetical Profile / Candidate Flight Risk Predictor</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-header-sub">Configure candidate attributes to estimate retention risk before onboarding</div>', unsafe_allow_html=True)
        
            c_col1, c_col2, c_col3 = st.columns(3)
            with c_col1:
                c_dept = st.selectbox("Department", ["Research & Development", "Sales", "Human Resources"])
                c_role = st.selectbox("Job Role", [
                    "Sales Executive", "Research Scientist", "Laboratory Technician",
                    "Manufacturing Director", "Healthcare Representative", "Manager",
                    "Sales Representative", "Research Director", "Human Resources"
                ])
                c_salary = st.number_input("Monthly Salary ($)", min_value=1500, max_value=25000, value=5500, step=250)
                c_travel = st.selectbox("Business Travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"])
            
            with c_col2:
                c_ot = st.selectbox("Overtime Required?", ["No", "Yes"])
                c_dist = st.slider("Commute Distance (Miles)", 1, 35, 8)
                c_tenure = st.slider("Company Tenure (Years)", 0, 30, 2)
                c_promo = st.slider("Years Since Last Promotion", 0, 15, 0)
            
            with c_col3:
                c_wlb = st.select_slider("Work-Life Balance (1-4)", [1, 2, 3, 4], value=3)
                c_sat = st.select_slider("Job Satisfaction (1-4)", [1, 2, 3, 4], value=3)
                c_env = st.select_slider("Environment Satisfaction (1-4)", [1, 2, 3, 4], value=3)
                c_stock = st.selectbox("Stock Option Level", [0, 1, 2, 3], index=1)
            
            if st.button("🚀 Calculate Calibrated Flight Risk", type="primary", use_container_width=True):
                # Synthesize valid record from neutral dataset medians/modes
                cust_emp = get_representative_default_profile(data).copy()
                cust_emp.update({
                    "Department": c_dept,
                    "JobRole": c_role,
                    "MonthlyIncome": c_salary,
                    "BusinessTravel": c_travel,
                    "OverTime": c_ot,
                    "DistanceFromHome": c_dist,
                    "YearsAtCompany": c_tenure,
                    "YearsSinceLastPromotion": c_promo,
                    "YearsInCurrentRole": min(int(cust_emp.get("YearsInCurrentRole", 2)), c_tenure),
                    "YearsWithCurrManager": min(int(cust_emp.get("YearsWithCurrManager", 2)), c_tenure),
                    "TotalWorkingYears": max(int(cust_emp.get("TotalWorkingYears", 5)), c_tenure),
                    "WorkLifeBalance": c_wlb,
                    "JobSatisfaction": c_sat,
                    "EnvironmentSatisfaction": c_env,
                    "StockOptionLevel": c_stock
                })
            
                cust_df = pd.DataFrame([cust_emp])
                X_cust, _ = prepare_calibrated_features(cust_df)
                cust_prob = float(primary_model.predict_proba(X_cust)[0, 1])
                cust_prob_pct = cust_prob * 100
            
                c_tier = "High" if cust_prob_pct >= 25.0 else ("Medium" if cust_prob_pct >= 16.0 else "Low")
                tier_color = COLOR_RISK_HIGH if c_tier == "High" else ("#C2410C" if c_tier == "Medium" else COLOR_GOOD)
            
                st.divider()
                r_c1, r_c2 = st.columns([1, 1.5])
                with r_c1:
                    g_cust = create_risk_gauge_chart(cust_prob, title="Estimated Flight Risk", height=200)
                    st.plotly_chart(g_cust, width="stretch")
                with r_c2:
                    st.markdown(f"""
                    <div style="background: {COLOR_BG_LIGHT}; border: 1px solid {COLOR_BORDER}; border-radius: 12px; padding: 1.25rem; margin-top: 0.5rem;">
                        <div style="font-size: 0.8rem; font-weight: 700; color: {COLOR_TEXT_MUTED}; text-transform: uppercase;">Predicted Risk Tier</div>
                        <div style="font-size: 1.8rem; font-weight: 800; color: {tier_color}; margin: 0.2rem 0;">{c_tier.upper()} RISK ({cust_prob_pct:.1f}%)</div>
                        <div style="font-size: 0.85rem; color: {COLOR_TEXT_MAIN}; line-height: 1.45;">
                            {'Elevated departure likelihood. Re-evaluate overtime requirements or adjust compensation benchmarks.' if c_tier == 'High' else ('Moderate flight alert. Onboarding check-ins recommended.' if c_tier == 'Medium' else 'Well-anchored candidate profile with low predicted attrition probability.')}
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                


# =============================================================================
# PAGE 4: RISK DRIVERS & DEMOGRAPHIC FAIRNESS
# =============================================================================
elif page == "Risk Analysis & Fairness":
    # Dynamically compute operational trigger metrics for active scope
    ot_yes_df = df_filtered[df_filtered["OverTime"] == "Yes"]
    ot_no_df = df_filtered[df_filtered["OverTime"] == "No"]
    ot_yes_rate = (ot_yes_df["Attrition"] == "Yes").mean() if len(ot_yes_df) > 0 else 0.0
    ot_no_rate = (ot_no_df["Attrition"] == "Yes").mean() if len(ot_no_df) > 0 else 0.0
    ot_multiplier = (ot_yes_rate / ot_no_rate) if ot_no_rate > 0 else 0.0

    early_cohort = df_filtered[df_filtered["YearsAtCompany"] <= 2]
    early_turnover_pct = ((early_cohort["Attrition"] == "Yes").mean() * 100) if len(early_cohort) > 0 else 0.0

    # Operational Triggers Row
    oc1, oc2, oc3 = st.columns(3)
    with oc1:
        st.markdown(f"""
        <div class="kpi-tile danger">
            <div class="kpi-tile-label">Overtime Churn Multiplier</div>
            <div class="kpi-tile-val" style="color: {COLOR_RISK_HIGH};">{ot_multiplier:.2f}x</div>
            <div class="kpi-tile-foot">Overtime vs. standard hours departure rate</div>
        </div>
        """, unsafe_allow_html=True)
    with oc2:
        st.markdown(f"""
        <div class="kpi-tile warning">
            <div class="kpi-tile-label">First 24-Month Window</div>
            <div class="kpi-tile-val">{early_turnover_pct:.1f}%</div>
            <div class="kpi-tile-foot">Turnover during early onboarding window</div>
        </div>
        """, unsafe_allow_html=True)
    with oc3:
        st.markdown(f"""
        <div class="kpi-tile">
            <div class="kpi-tile-label">Operating Cutoff</div>
            <div class="kpi-tile-val">{op_threshold * 100:.0f}%</div>
            <div class="kpi-tile-foot">{engine_info["short"]} alert threshold, chosen on training data</div>
        </div>
        """, unsafe_allow_html=True)

    # Risk Distribution & Role Ranking
    cr1, cr2 = st.columns(2)
    with cr1:
        with st.container(border=True, key="card_8"):
            st.markdown('<div class="card-header-title">Calibrated Flight Risk Distribution</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-header-sub">Staff headcount across calibrated probability brackets</div>', unsafe_allow_html=True)
        
            bins = [0.0, 0.10, 0.16, 0.25, 0.40, 1.0]
            labels = ["0–10% (Minimal)", "10–16% (Low)", "16–25% (Medium Alert)", "25–40% (High)", "40%+ (Critical)"]
            df_dist = df_risk.copy()
            df_dist["Prob_Bin"] = pd.cut(df_dist["Calibrated_Probability"], bins=bins, labels=labels)
            dist_counts = df_dist["Prob_Bin"].value_counts(sort=False).reset_index()
            dist_counts.columns = ["Risk_Bracket", "Employee_Count"]
        
            fig_dist = px.bar(
                dist_counts,
                x="Risk_Bracket",
                y="Employee_Count",
                color="Risk_Bracket",
                color_discrete_sequence=["#E7E1D8", "#D6CEC2", "#F9A66C", "#EF7A3A", "#C2410C"],
                text="Employee_Count",
                height=300
            )
            fig_dist = format_modern_plotly_chart(fig_dist)
            fig_dist.update_layout(showlegend=False, xaxis_title="Calibrated Probability Range", yaxis_title="Staff Count")
            fig_dist.update_traces(textposition="outside")
            st.plotly_chart(fig_dist, width="stretch")
        
    with cr2:
        with st.container(border=True, key="card_9"):
            st.markdown('<div class="card-header-title">Job Role Flight Risk Ranking (% High Risk)</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-header-sub">Proportion of high-risk personnel by job title</div>', unsafe_allow_html=True)
        
            role_agg = df_risk.groupby("JobRole").agg(
                Total=("EmployeeNumber", "count"),
                HighRisk=("Risk_Level", lambda x: (x == "High").sum()),
                AvgRisk=("Flight_Risk_Score", "mean")
            ).reset_index()
            role_agg["HighRiskPct"] = (role_agg["HighRisk"] / role_agg["Total"] * 100).round(1)
            role_agg = role_agg.sort_values(by="HighRiskPct", ascending=True)
        
            fig_role = px.bar(
                role_agg,
                y="JobRole",
                x="HighRiskPct",
                orientation="h",
                text=role_agg["HighRiskPct"].apply(lambda v: f"{v:.1f}%"),
                color="HighRiskPct",
                color_continuous_scale=["#FFE1CB", "#F9A66C", "#C2410C"],
                height=300
            )
            fig_role = format_modern_plotly_chart(fig_role)
            fig_role.update_layout(coloraxis_showscale=False, xaxis_title="High Risk Proportion (%)", yaxis_title="")
            fig_role.update_traces(textposition="outside")
            st.plotly_chart(fig_role, width="stretch")

    # Demographic Fairness & Subgroup Disparity Audit
    with st.container(border=True, key="card_10"):
        st.markdown('<div class="card-header-title">Demographic Fairness & External Subgroup Auditing</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-header-sub">Protected attributes (Age, Gender, MaritalStatus) are strictly excluded from predictive inputs. Audited externally on metadata container S.</div>', unsafe_allow_html=True)
    
        # PROMINENT DISCLOSURE OF AGE-GROUP SENSITIVITY DISPARITY (live, for the selected engine)
        fairness_bench = load_fairness_benchmark(engine)
        young = fairness_bench.get("Under 40", {})
        older = fairness_bench.get("40 and Over", {})
        st.markdown(f"""
        <div class="saas-disparity">
            <strong>Mandatory disclosure: age-group performance gap (ADEA protected cohort)</strong><br>
            Audit of the <strong>{engine_info["label"]}</strong> on the held-out test partition (N=294) at its {op_threshold:.0%} alert threshold:
            <ul>
                <li><strong>Employees Under 40:</strong> Model Recall = <strong>{young.get("Recall", "N/A")}</strong> (False Negative Rate = <strong>{young.get("FNR", "N/A")}</strong>).</li>
                <li><strong>Employees 40 and Over:</strong> Model Recall = <strong>{older.get("Recall", "N/A")}</strong> (False Negative Rate = <strong>{older.get("FNR", "N/A")}</strong>).</li>
            </ul>
            <strong>Operational HR Directive:</strong> Never assume that an absence of a model alert implies retention security for senior or tenured staff. Proactive human-centered stay interviews must be conducted universally.
        </div>
        """, unsafe_allow_html=True)

        col_g, col_a = st.columns(2)
        with col_g:
            st.markdown("**Gender Cohort Monitoring (Active Workforce & Test Benchmark)**")
            gender_tbl = data_risk.groupby("Gender").agg(
                Active_Headcount=("EmployeeNumber", "count"),
                Predicted_Alerts=("Risk_Level", lambda x: (x.isin(["High", "Medium"])).sum()),
                Avg_Flight_Risk=("Flight_Risk_Score", "mean")
            ).reset_index().merge(
                data.groupby("Gender").agg(Historical_Rate=("Attrition", lambda x: (x == "Yes").mean() * 100)).reset_index(),
                on="Gender", how="left"
            )
            gender_tbl["Selection_Rate_%"] = (gender_tbl["Predicted_Alerts"] / gender_tbl["Active_Headcount"] * 100).round(1)
            gender_tbl["Avg_Flight_Risk"] = gender_tbl["Avg_Flight_Risk"].round(1).astype(str) + "%"
            gender_tbl["Historical_Rate_%"] = gender_tbl["Historical_Rate"].round(1).astype(str) + "%"
        
            gender_tbl["Test_FPR"] = gender_tbl["Gender"].map(lambda x: fairness_bench.get(x, {}).get("FPR", "N/A"))
            gender_tbl["Test_FNR"] = gender_tbl["Gender"].map(lambda x: fairness_bench.get(x, {}).get("FNR", "N/A"))
        
            st.dataframe(gender_tbl.rename(columns={
                "Active_Headcount": "Headcount",
                "Predicted_Alerts": "Alerts (≥16%)",
                "Selection_Rate_%": "Alert Rate %",
                "Avg_Flight_Risk": "Avg Calibrated Risk",
                "Historical_Rate_%": "Past Turnover %",
                "Test_FPR": "Test FPR",
                "Test_FNR": "Test FNR"
            }), hide_index=True, width="stretch")
        
        with col_a:
            st.markdown("**ADEA Age Cohort Monitoring (Active Workforce & Test Benchmark)**")
            data_age = data.copy()
            data_age["ADEA_Cohort"] = np.where(data_age["Age"] >= 40, "40 and Over", "Under 40")
            data_age_risk = data_age[data_age["Attrition"] == "No"] if current_only else data_age
            age_tbl = data_age_risk.groupby("ADEA_Cohort").agg(
                Active_Headcount=("EmployeeNumber", "count"),
                Predicted_Alerts=("Risk_Level", lambda x: (x.isin(["High", "Medium"])).sum()),
                Avg_Flight_Risk=("Flight_Risk_Score", "mean")
            ).reset_index().merge(
                data_age.groupby("ADEA_Cohort").agg(Historical_Rate=("Attrition", lambda x: (x == "Yes").mean() * 100)).reset_index(),
                on="ADEA_Cohort", how="left"
            )
            age_tbl["Selection_Rate_%"] = (age_tbl["Predicted_Alerts"] / age_tbl["Active_Headcount"] * 100).round(1)
            age_tbl["Avg_Flight_Risk"] = age_tbl["Avg_Flight_Risk"].round(1).astype(str) + "%"
            age_tbl["Historical_Rate_%"] = age_tbl["Historical_Rate"].round(1).astype(str) + "%"
        
            age_tbl["Test_FPR"] = age_tbl["ADEA_Cohort"].map(lambda x: fairness_bench.get(x, {}).get("FPR", "N/A"))
            age_tbl["Test_FNR"] = age_tbl["ADEA_Cohort"].map(lambda x: fairness_bench.get(x, {}).get("FNR", "N/A"))
        
            st.dataframe(age_tbl.rename(columns={
                "ADEA_Cohort": "Age Cohort",
                "Active_Headcount": "Headcount",
                "Predicted_Alerts": "Alerts (≥16%)",
                "Selection_Rate_%": "Alert Rate %",
                "Avg_Flight_Risk": "Avg Calibrated Risk",
                "Historical_Rate_%": "Past Turnover %",
                "Test_FPR": "Test FPR",
                "Test_FNR": "Test FNR"
            }), hide_index=True, width="stretch")
        


# =============================================================================
# PAGE 5: MODEL PERFORMANCE (LR baseline vs Random Forest, frozen holdout)
# =============================================================================
elif page == "Model Performance":
    evals = {e: get_engine_evaluation(e) for e in ENGINES}
    engine_colors = {"lr": "#1C1917", "rf": "#E8590C"}
    lr_ev, rf_ev = evals["lr"], evals["rf"]
    lr_op, rf_op = lr_ev["at_operating_threshold"], rf_ev["at_operating_threshold"]
    n_hold, n_leave = lr_ev["n_holdout"], lr_ev["n_leavers"]

    with st.container(border=True, key="card_11"):
        st.markdown('<div class="card-header-title">Model Evaluation on the Frozen Holdout</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="card-header-sub">Both engines use the same 32 inputs and the same training split; every number below comes from '
            f'the {n_hold}-employee holdout ({n_leave} leavers) that neither model was trained or tuned on. Each engine is judged at its own alert '
            f'threshold, chosen on training data only. Recall and F1 come first: the goal is to catch leavers without flooding HR with false alarms.</div>',
            unsafe_allow_html=True)

        better = "lr" if lr_op["f1"] >= rf_op["f1"] else "rf"
        st.info(
            f"At their operating thresholds the Logistic Regression catches **{lr_op['tp']} of {n_leave}** leavers "
            f"(recall {lr_op['recall']:.0%}, F1 {lr_op['f1']:.2f}) and the Random Forest **{rf_op['tp']} of {n_leave}** "
            f"(recall {rf_op['recall']:.0%}, F1 {rf_op['f1']:.2f}). PR-AUC: LR {lr_ev['pr_auc']:.3f} vs RF {rf_ev['pr_auc']:.3f}; "
            f"ROC-AUC: LR {lr_ev['roc_auc']:.3f} vs RF {rf_ev['roc_auc']:.3f}. "
            f"With only {n_leave} leavers the 95% intervals overlap, so treat small gaps as noise. "
            f"{ENGINES[better]['short']} has the higher F1 here."
        )

        rows = []
        for e, ev in evals.items():
            o = ev["at_operating_threshold"]
            ci = ev["ci_95"]
            rows.append({
                "Engine": ENGINES[e]["label"] + (" (default)" if e == DEFAULT_ENGINE else ""),
                "Alert threshold": f"{o['threshold']:.0%}",
                "Recall": f"{o['recall']:.1%}  [{ci['recall'][0]:.0%}–{ci['recall'][1]:.0%}]",
                "Precision": f"{o['precision']:.1%}",
                "F1": f"{o['f1']:.3f}  [{ci['f1'][0]:.2f}–{ci['f1'][1]:.2f}]",
                "ROC-AUC": f"{ev['roc_auc']:.3f}",
                "PR-AUC": f"{ev['pr_auc']:.3f}  [{ci['pr_auc'][0]:.2f}–{ci['pr_auc'][1]:.2f}]",
                "Brier": f"{ev['brier']:.4f}",
                "Caught / missed / false alarms": f"{o['tp']} / {o['fn']} / {o['fp']}",
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Brackets: 95% bootstrap intervals (1,000 holdout resamples). Brier score: lower is better (probability accuracy). "
                   f"PR-AUC of random guessing = leaver share = {n_leave / n_hold:.3f}.")

    # ROC + PR curves
    cv1, cv2 = st.columns(2)
    with cv1:
        with st.container(border=True, key="card_12"):
            st.markdown('<div class="card-header-title">ROC Curve</div>', unsafe_allow_html=True)
            fig_roc = go.Figure()
            for e, ev in evals.items():
                fig_roc.add_trace(go.Scatter(x=ev["roc_curve"]["fpr"], y=ev["roc_curve"]["tpr"], mode="lines",
                                             name=f"{ENGINES[e]['short']} (AUC {ev['roc_auc']:.3f})",
                                             line=dict(color=engine_colors[e], width=2.5)))
            fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                                         line=dict(color="#C9BFB2", dash="dash")))
            fig_roc = format_modern_plotly_chart(fig_roc, height=340)
            fig_roc.update_layout(xaxis_title="False positive rate", yaxis_title="True positive rate (recall)")
            st.plotly_chart(fig_roc, width="stretch")
    with cv2:
        with st.container(border=True, key="card_13"):
            st.markdown('<div class="card-header-title">Precision–Recall Curve</div>', unsafe_allow_html=True)
            fig_pr = go.Figure()
            for e, ev in evals.items():
                fig_pr.add_trace(go.Scatter(x=ev["pr_curve"]["recall"], y=ev["pr_curve"]["precision"], mode="lines",
                                            name=f"{ENGINES[e]['short']} (AP {ev['pr_auc']:.3f})",
                                            line=dict(color=engine_colors[e], width=2.5)))
            fig_pr.add_hline(y=n_leave / n_hold, line_dash="dash", line_color="#C9BFB2",
                             annotation_text="random guess", annotation_position="bottom right")
            fig_pr = format_modern_plotly_chart(fig_pr, height=340)
            fig_pr.update_layout(xaxis_title="Recall (share of leavers caught)", yaxis_title="Precision (share of alerts correct)")
            st.plotly_chart(fig_pr, width="stretch")

    # Confusion matrices at operating thresholds
    with st.container(border=True, key="card_14"):
        st.markdown('<div class="card-header-title">Confusion Matrices at Each Engine\'s Alert Threshold</div>', unsafe_allow_html=True)
        cm_cols = st.columns(len(evals))
        for col, (e, ev) in zip(cm_cols, evals.items()):
            o = ev["at_operating_threshold"]
            z = [[o["tn"], o["fp"]], [o["fn"], o["tp"]]]
            fig_cm = go.Figure(go.Heatmap(
                z=z, x=["Predicted: stays", "Predicted: leaves"], y=["Actually stayed", "Actually left"],
                text=[[f"{o['tn']}<br>correctly cleared", f"{o['fp']}<br>false alarms"],
                      [f"{o['fn']}<br>missed leavers", f"{o['tp']}<br>caught leavers"]],
                texttemplate="%{text}", colorscale=[[0, "#FBFAF8"], [1, engine_colors[e]]], showscale=False))
            fig_cm = format_modern_plotly_chart(fig_cm, height=280)
            fig_cm.update_layout(title=f"{ENGINES[e]['short']} @ {o['threshold']:.0%}", yaxis_autorange="reversed")
            with col:
                st.plotly_chart(fig_cm, width="stretch")

    # Threshold explorer for the selected engine
    with st.container(border=True, key="card_15"):
        st.markdown(f'<div class="card-header-title">Threshold Explorer — {engine_info["label"]}</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-header-sub">Move the alert threshold to see the recall / precision trade-off. '
                    'Illustration only: the operating threshold itself was chosen on training data, never on this holdout.</div>',
                    unsafe_allow_html=True)
        sel = evals[engine]
        y_h, p_h = np.array(sel["y_true"]), np.array(sel["probabilities"])
        thr_pick = st.slider("Alert threshold", 0.05, 0.60, float(round(op_threshold, 2)), 0.01, format="%.2f",
                             key=f"thr_explorer_{engine}")
        pred_h = p_h >= thr_pick
        tp_h, fp_h = int((pred_h & (y_h == 1)).sum()), int((pred_h & (y_h == 0)).sum())
        fn_h = int(((~pred_h) & (y_h == 1)).sum())
        rec_h = tp_h / max(tp_h + fn_h, 1)
        prec_h = tp_h / max(tp_h + fp_h, 1)
        f1_h = 2 * tp_h / max(2 * tp_h + fp_h + fn_h, 1)
        t1, t2, t3, t4 = st.columns(4)
        t1.metric("Recall", f"{rec_h:.1%}", f"{(rec_h - sel['at_operating_threshold']['recall']) * 100:+.1f} pts vs operating")
        t2.metric("Precision", f"{prec_h:.1%}", f"{(prec_h - sel['at_operating_threshold']['precision']) * 100:+.1f} pts vs operating")
        t3.metric("F1", f"{f1_h:.3f}", f"{f1_h - sel['at_operating_threshold']['f1']:+.3f} vs operating")
        t4.metric("Employees flagged", f"{tp_h + fp_h}", f"{tp_h} leavers caught, {fp_h} false alarms", delta_color="off")

    # Subgroup error rates for both engines
    with st.container(border=True, key="card_16"):
        st.markdown('<div class="card-header-title">Subgroup Error Rates (Holdout, Operating Thresholds)</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-header-sub">Neither engine uses Age or Gender as inputs; they are used here only to audit errors. '
                    'Missed leavers (FNR) in the 40+ group are the main disparity to watch.</div>', unsafe_allow_html=True)
        sg_rows = []
        for g in ["Female", "Male", "Under 40", "40 and Over"]:
            row = {"Group": g, "Employees": evals["lr"]["subgroups"][g]["n_total"], "Leavers": evals["lr"]["subgroups"][g]["n_pos"]}
            for e, ev in evals.items():
                s = ev["subgroups"][g]
                row[f"{ENGINES[e]['short']} recall"] = f"{s['recall']:.0%}"
                row[f"{ENGINES[e]['short']} missed (FNR)"] = f"{s['fnr']:.0%}"
                row[f"{ENGINES[e]['short']} false alarms (FPR)"] = f"{s['fpr']:.0%}"
            sg_rows.append(row)
        st.dataframe(pd.DataFrame(sg_rows), hide_index=True, width="stretch")

    # Training cross-validation (model development stage)
    cv_path = project_root / "reports" / "experiments" / "cv_metrics_summary.csv"
    if cv_path.exists():
        with st.container(border=True, key="card_17"):
            st.markdown('<div class="card-header-title">Model Development: 5-Fold Cross-Validation on the Training Split</div>', unsafe_allow_html=True)
            st.markdown('<div class="card-header-sub">All candidates trained during development (src/experiments.py), scored out-of-fold on the 1,176 training employees. '
                        'This is where models and thresholds were chosen; the holdout above was only used once, at the end.</div>',
                        unsafe_allow_html=True)
            cv_df = pd.read_csv(cv_path)
            cv_show = pd.DataFrame({
                "Model": cv_df["Model"],
                "CV PR-AUC": cv_df["CV_PR_AUC_Mean"].map("{:.3f}".format) + " ± " + cv_df["CV_PR_AUC_Std"].map("{:.3f}".format),
                "CV ROC-AUC": cv_df["CV_ROC_AUC_Mean"].map("{:.3f}".format) + " ± " + cv_df["CV_ROC_AUC_Std"].map("{:.3f}".format),
                "F1-optimal threshold": cv_df["Optimal_Threshold"].map("{:.2f}".format),
                "Recall @ threshold": cv_df["Recall_at_Optimal"].map("{:.1%}".format),
                "F1 @ threshold": cv_df["F1_at_Optimal"].map("{:.3f}".format),
            })
            st.dataframe(cv_show, hide_index=True, width="stretch")


# =============================================================================
# PAGE 6: STRATEGIC PLAYBOOKS & ENTERPRISE IMPACT
# =============================================================================
elif page == "Strategic Insights":
    # Executive Insights Cards
    f1, f2 = st.columns(2)
    with f1:
        st.markdown(f"""
        <div class="saas-card">
            <h4 style="color: {COLOR_NAVY_DARK}; margin-top: 0;">1. The Overtime Flight Multiplier</h4>
            <p style="font-size: 0.86rem; color: {COLOR_TEXT_MUTED}; line-height: 1.5;">
                Staff with recurring overtime exhibit a <strong>30.5% turnover rate</strong> compared to 10.4% for standard hours. 
                Overtime shifts calibrated probability upwards by an average of <strong>+12% to +17% points</strong>.
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(f"""
        <div class="saas-card">
            <h4 style="margin-top: 0;">3. The 24-Month Onboarding Window</h4>
            <p style="font-size: 0.86rem; color: {COLOR_TEXT_MUTED}; line-height: 1.5;">
                Turnover is front-loaded: <strong>29.8% of new hires depart within their first 2 years</strong>, falling to 13.8% in years 3–5. 
                Structured peer mentorship in the first 180 days is essential.
            </p>
        </div>
        """, unsafe_allow_html=True)
    with f2:
        st.markdown(f"""
        <div class="saas-card">
            <h4 style="margin-top: 0;">2. Role Turnover Concentration</h4>
            <p style="font-size: 0.86rem; color: {COLOR_TEXT_MUTED}; line-height: 1.5;">
                <strong>Sales Representatives (39.8%)</strong> and <strong>Lab Technicians (23.9%)</strong> represent acute turnover hubs. 
                Entry compensation alignment and commission transparency yield high defensive leverage.
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(f"""
        <div class="saas-card">
            <h4 style="margin-top: 0;">4. Promotion Recency & Stagnation</h4>
            <p style="font-size: 0.86rem; color: {COLOR_TEXT_MUTED}; line-height: 1.5;">
                Risk elevates among staff with <strong>4+ years without title progression</strong> (16.3% turnover). 
                Transparent competency roadmaps neutralize stagnation before passive external job searching begins.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
    # Global Feature Importance Chart
    with st.container(border=True, key="card_18"):
        st.markdown('<div class="card-header-title">Global Turnover Drivers (Calibrated Probability Space)</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-header-sub">Mean absolute impact on calibrated turnover probability (percentage points)</div>', unsafe_allow_html=True)
    
        drivers_data = get_cached_global_drivers(engine, explainer, top_n=10)
    
        fig_glob = px.bar(
            drivers_data[::-1],
            x="Mean_Prob_Impact_%",
            y="Feature",
            orientation="h",
            color="Mean_Prob_Impact_%",
            color_continuous_scale=["#FDDCC4", "#F9A66C", "#E8590C", "#C2410C"],
            hover_data={"Category": True, "Mean_Prob_Impact_%": ":.2f"},
            text=drivers_data[::-1]["Mean_Prob_Impact_%"].apply(lambda v: f"{v:.2f} pts"),
            height=360,
        )
        fig_glob.update_layout(coloraxis_showscale=False)
        fig_glob = format_modern_plotly_chart(fig_glob)
        fig_glob.update_layout(xaxis_title="Mean absolute impact on risk (percentage points)", yaxis_title="")
        fig_glob.update_traces(textposition="outside")
        st.plotly_chart(fig_glob, width="stretch")
    
    # Prescriptive Retention Playbooks
    with st.container(border=True, key="card_19"):
        st.markdown('<div class="card-header-title">Prescriptive Retention Playbooks</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-header-sub">Actionable voluntary intervention strategies for managers and HR business partners</div>', unsafe_allow_html=True)
    
        pb1, pb2 = st.columns(2)
        with pb1:
            st.markdown("""
            <div class="action-pill-box" style="margin-bottom: 0.8rem;">
                <strong>Workload & Overtime Governance</strong><br>
                Establish quarterly caps on consecutive overtime hours. Implement manager notifications when team members exceed 15% overtime over a rolling 60-day window to prevent burnout.
            </div>
            <div class="action-pill-box">
                <strong>Targeted Sales & Lab Tech Compensation Reviews</strong><br>
                Sales Representatives (39.8% turnover) and Lab Technicians (23.9% turnover) represent the highest risk roles. Align baseline compensation with median benchmarks to neutralize external poaching.
            </div>
            """, unsafe_allow_html=True)
        with pb2:
            st.markdown("""
            <div class="action-pill-box" style="margin-bottom: 0.8rem;">
                <strong>Structured 90-Day & 18-Month Onboarding Milestones</strong><br>
                Pair all new hires in their first 24 months with senior peer mentors outside their reporting chain. Schedule structured 90-day sentiment checks to identify early friction.
            </div>
            <div class="action-pill-box">
                <strong>Transparent Career & Promotion Roadmaps</strong><br>
                For employees with 4+ years since their last title progression, mandate a formal career growth conversation to map specific competencies required for advancement.
            </div>
            """, unsafe_allow_html=True)

    # Illustrative ROI Planning Simulator
    with st.container(border=True, key="card_20"):
        st.markdown('<div class="card-header-title">Illustrative Retention ROI Planning Simulator</div>', unsafe_allow_html=True)
        st.markdown('<div class="card-header-sub">Simulate potential cost protection based on benchmark replacement assumptions (1.5x salary = 18 months salary)</div>', unsafe_allow_html=True)
    
        sc1, sc2 = st.columns([1, 2])
        with sc1:
            high_risk_total = max(1, int((df_risk["Risk_Level"] == "High").sum()))
            sim_saved = st.slider(
                "Target High-Risk Staff Retained",
                min_value=1,
                max_value=min(40, high_risk_total),
                value=min(10, high_risk_total),
                step=1
            )
            avg_high_salary = df_risk[df_risk["Risk_Level"] == "High"]["MonthlyIncome"].mean()
            if pd.isna(avg_high_salary) or avg_high_salary == 0:
                avg_high_salary = data["MonthlyIncome"].mean()
            
        with sc2:
            unit_cost = avg_high_salary * 18
            sim_total = sim_saved * unit_cost
        
            st.markdown(f"""
            <div class="simulator-delta-box">
                <div class="eyebrow" style="color:#2F5B3E;">Estimated scenario cost protected</div>
                <div style="font-size: 2.2rem; font-weight: 650; letter-spacing: -0.04em; color: #2F5B3E; margin: 0.25rem 0;">${sim_total:,.0f}</div>
                <div style="font-size: 0.82rem; color: #2F5B3E;">
                    Simulates retaining <strong>{sim_saved} team members</strong> at an illustrative benchmark of <strong>${unit_cost:,.0f}</strong> per departure (1.5x annual base salary).
                </div>
            </div>
            """, unsafe_allow_html=True)