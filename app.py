"""CreditWise Loan System: Streamlit underwriting dashboard."""

from __future__ import annotations

import html
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.explain import explain_prediction
from src.features import NUMERIC_FEATURES, RAW_FEATURES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "loan_pipeline.joblib"
RISK_APPETITE = {"Strict": 0.70, "Balanced": 0.50, "Lenient": 0.30}

st.set_page_config(
    page_title="CreditWise Loan System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Dark fintech theme: transparent header, compact zero-scroll layout, mobile responsive.
CSS = """
<style>
@keyframes fadeSlideUp {
    from { opacity: 0; transform: translateY(8px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes subtlePulse {
    0%, 100% { box-shadow: 0 0 0 0 rgba(56, 189, 248, 0.16); }
    50% { box-shadow: 0 0 18px 2px rgba(56, 189, 248, 0.10); }
}

@keyframes floatSlow {
    0%, 100% { transform: translateY(0px); }
    50% { transform: translateY(-3px); }
}

@keyframes barShimmer {
    0% { background-position: 0% 50%; }
    100% { background-position: 200% 50%; }
}

@keyframes zoomPulseCircle {
    0%, 100% {
        transform: scale(0.76);
        opacity: 0.65;
        box-shadow: 0 0 0 0 rgba(56, 189, 248, 0.45);
    }
    50% {
        transform: scale(1.18);
        opacity: 1;
        box-shadow: 0 0 24px 5px rgba(16, 185, 129, 0.25);
    }
}

header[data-testid="stHeader"] {
    background: transparent !important;
    backdrop-filter: none !important;
}

.boot-screen {
    min-height: 55vh;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 0.9rem;
    padding: 1rem;
    text-align: center;
    animation: fadeSlideUp 0.3s ease-out both;
}

.boot-circle {
    width: 50px;
    height: 50px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 35%, #38bdf8 0%, #0284c7 55%, #10b981 100%);
    animation: zoomPulseCircle 1.35s ease-in-out infinite;
}

.boot-title {
    font-size: 1rem;
    font-weight: 700;
    color: #f8fafc;
}

.boot-sub {
    font-size: 0.8rem;
    color: #94a3b8;
    margin-top: -0.45rem;
}

.stApp {
    background:
        radial-gradient(circle at 12% 10%, rgba(14, 165, 233, 0.14), transparent 36%),
        radial-gradient(circle at 88% 18%, rgba(16, 185, 129, 0.10), transparent 34%),
        linear-gradient(180deg, #070b14 0%, #0b1120 100%);
    color: #f1f5f9;
    overflow-x: hidden;
}

.block-container {
    padding-top: 1.55rem !important;
    padding-bottom: 0.5rem !important;
    padding-left: 1.5rem !important;
    padding-right: 1.5rem !important;
    max-width: 100% !important;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #090f1d 0%, #0d1629 55%, #080d18 100%);
    border-right: 1px solid rgba(56, 189, 248, 0.16);
}

.sb-brand {
    background: linear-gradient(135deg, rgba(14, 165, 233, 0.16), rgba(16, 185, 129, 0.10));
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 11px;
    padding: 0.6rem 0.7rem;
}

.sb-brand-row {
    display: flex;
    align-items: center;
    gap: 0.55rem;
}

.sb-title {
    font-size: 0.96rem;
    font-weight: 800;
    color: #f8fafc;
    line-height: 1.15;
}

.sb-sub {
    font-size: 0.7rem;
    color: #94a3b8;
    margin-top: 0.1rem;
}

.sb-accent-line {
    height: 2px;
    margin-top: 0.45rem;
    border-radius: 999px;
    background: linear-gradient(90deg, #38bdf8, #10b981, #38bdf8);
    background-size: 200% 100%;
    animation: barShimmer 4s linear infinite;
}

.sb-card {
    background: rgba(15, 23, 42, 0.78);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 10px;
    padding: 0.55rem 0.65rem;
    margin-top: 0.45rem;
}

.sb-heading {
    font-size: 0.65rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    color: #38bdf8;
    margin-bottom: 0.3rem;
}

.sb-step {
    display: flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.75rem;
    color: #e2e8f0;
    margin-bottom: 0.25rem;
}

.sb-num {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    width: 16px;
    height: 16px;
    border-radius: 50%;
    font-size: 0.65rem;
    font-weight: 700;
    color: #070b14;
    background: #38bdf8;
    flex-shrink: 0;
}

.sb-metric-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.3rem;
}

.sb-pill {
    background: rgba(11, 18, 34, 0.9);
    border: 1px solid rgba(56, 189, 248, 0.2);
    border-radius: 7px;
    padding: 0.3rem 0.42rem;
}

.sb-pill-title {
    font-size: 0.7rem;
    font-weight: 700;
    color: #34d399;
}

.sb-pill-desc {
    font-size: 0.63rem;
    color: #94a3b8;
}

.hero-banner {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.92), rgba(17, 24, 39, 0.85));
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 14px;
    padding: 0.62rem 1rem;
    margin-bottom: 0.5rem;
    animation: fadeSlideUp 0.4s ease-out both, subtlePulse 4.5s ease-in-out infinite;
}

.hero-top {
    display: flex;
    align-items: center;
    gap: 0.8rem;
}

.hero-svg {
    flex-shrink: 0;
    animation: floatSlow 3.8s ease-in-out infinite;
}

.hero-badge {
    display: inline-block;
    font-size: 0.64rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #38bdf8;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.28);
    padding: 0.12rem 0.5rem;
    border-radius: 999px;
    margin-bottom: 0.18rem;
}

.hero-title {
    margin: 0;
    font-size: 1.28rem;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: #f8fafc;
    line-height: 1.15;
}

.hero-subtitle {
    margin: 0.15rem 0 0 0;
    font-size: 0.8rem;
    color: #94a3b8;
    line-height: 1.25;
}

.section-tag {
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #38bdf8;
    margin-top: 0.1rem;
    margin-bottom: 0.2rem;
}

div[data-testid="stForm"] {
    background: rgba(15, 23, 42, 0.76);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
    padding: 0.58rem 0.85rem !important;
    animation: fadeSlideUp 0.45s ease-out both;
}

div[data-testid="stForm"] label p,
.stSelectbox label p,
.stNumberInput label p,
.stSlider label p {
    font-size: 0.74rem !important;
    margin-bottom: 0.08rem !important;
}

div[data-testid="stForm"] div[data-baseweb="select"] > div,
div[data-testid="stForm"] div[data-baseweb="input"] > div {
    min-height: 1.9rem !important;
    padding-top: 0.04rem !important;
    padding-bottom: 0.04rem !important;
    font-size: 0.82rem !important;
}

.submit-spacer {
    height: 1.2rem;
}

.stButton > button,
div[data-testid="stFormSubmitButton"] > button {
    width: 100%;
    background: linear-gradient(90deg, #0284c7 0%, #0ea5e9 55%, #10b981 100%);
    color: #ffffff !important;
    font-weight: 700;
    font-size: 0.88rem;
    border-radius: 9px;
    padding: 0.45rem 1rem !important;
    min-height: 2.25rem !important;
    border: none;
    transition: transform 0.2s ease, box-shadow 0.2s ease, filter 0.2s ease;
}

.stButton > button:hover,
div[data-testid="stFormSubmitButton"] > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 20px rgba(14, 165, 233, 0.3);
    filter: brightness(1.06);
    color: #ffffff !important;
}

.result-placeholder {
    background: rgba(15, 23, 42, 0.65);
    border: 1px dashed rgba(56, 189, 248, 0.28);
    border-radius: 14px;
    padding: 1.1rem 1rem;
    color: #94a3b8;
    font-size: 0.85rem;
}

.decision-approved {
    background: linear-gradient(135deg, rgba(6, 78, 59, 0.78), rgba(15, 23, 42, 0.95));
    border: 1px solid rgba(52, 211, 153, 0.45);
    border-left: 5px solid #10b981;
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
    color: #ecfdf5;
    margin-bottom: 0.55rem;
}

.decision-rejected {
    background: linear-gradient(135deg, rgba(127, 29, 29, 0.75), rgba(15, 23, 42, 0.95));
    border: 1px solid rgba(248, 113, 113, 0.45);
    border-left: 5px solid #ef4444;
    border-radius: 12px;
    padding: 0.75rem 0.95rem;
    color: #fef2f2;
    margin-bottom: 0.55rem;
}

.decision-header {
    display: flex;
    align-items: center;
    gap: 0.5rem;
    font-size: 1.05rem;
    font-weight: 700;
    color: #ffffff;
}

.decision-sub {
    margin-top: 0.24rem;
    font-size: 0.86rem;
    color: #e2e8f0;
}

.kpi-card {
    background: linear-gradient(160deg, #111c33 0%, #0d1526 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-top: 3px solid #38bdf8;
    border-radius: 11px;
    padding: 0.7rem 0.85rem;
    box-shadow: 0 6px 16px rgba(0, 0, 0, 0.3);
    margin-top: 0.5rem;
}

.kpi-label {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #94a3b8;
    margin-bottom: 0.2rem;
}

.kpi-value {
    font-size: 1.25rem;
    font-weight: 800;
    color: #f8fafc;
    line-height: 1.15;
}

.kpi-hint {
    margin-top: 0.2rem;
    font-size: 0.7rem;
    color: #38bdf8;
}

@media (max-width: 768px) {
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 1.2rem !important;
        padding-left: 0.85rem !important;
        padding-right: 0.85rem !important;
    }

    .hero-banner {
        padding: 0.8rem 0.95rem;
        border-radius: 12px;
    }

    .hero-top {
        gap: 0.65rem;
    }

    .hero-svg {
        width: 38px;
        height: 38px;
    }

    .hero-title {
        font-size: 1.2rem;
    }

    .hero-subtitle {
        font-size: 0.78rem;
        line-height: 1.35;
    }

    div[data-testid="stForm"] {
        padding: 0.7rem 0.8rem !important;
        border-radius: 12px;
    }

    div[data-testid="stForm"] label p,
    .stSelectbox label p,
    .stNumberInput label p,
    .stSlider label p {
        font-size: 0.82rem !important;
    }

    div[data-testid="stForm"] div[data-baseweb="select"] > div,
    div[data-testid="stForm"] div[data-baseweb="input"] > div {
        min-height: 2.5rem !important;
        font-size: 0.92rem !important;
    }

    .submit-spacer {
        height: 0.35rem;
    }

    .stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        min-height: 2.75rem !important;
        font-size: 0.95rem;
    }

    .result-placeholder {
        padding: 0.85rem;
        border-radius: 12px;
    }

    .decision-header {
        font-size: 1rem;
    }

    .kpi-value {
        font-size: 1.15rem;
    }
}
.drv-card { background: rgba(15, 23, 42, 0.76); border: 1px solid rgba(148, 163, 184, 0.16);
  border-radius: 12px; padding: 0.5rem 0.85rem; margin-top: 0.5rem; }
.drv-title { font-size: 0.68rem; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
  color: #38bdf8; margin-bottom: 0.2rem; }
.drv-row { display: flex; justify-content: space-between; gap: 0.6rem; font-size: 0.78rem;
  padding: 0.14rem 0; color: #e2e8f0; }
.drv-up { color: #34d399; font-weight: 700; white-space: nowrap; }
.drv-down { color: #f87171; font-weight: 700; white-space: nowrap; }
.drv-note { font-size: 0.66rem; color: #94a3b8; margin-top: 0.15rem; }
.sb-pill-val { font-size: 1.05rem; font-weight: 800; color: #f8fafc; }
.warn-note { margin-top: 0.4rem; padding: 0.4rem 0.7rem; border-radius: 9px; font-size: 0.74rem;
  color: #fde68a; background: rgba(120, 83, 9, 0.28); border: 1px solid rgba(251, 191, 36, 0.35); }

</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_artifact(path: str, modified: float):
    return joblib.load(path)


boot_slot = st.empty()
boot_slot.markdown(
    '<div class="boot-screen"><div class="boot-circle"></div>'
    '<div class="boot-title">CreditWise Loan System</div>'
    '<div class="boot-sub">Initializing risk underwriting engine...</div></div>',
    unsafe_allow_html=True,
)
artifact = (
    load_artifact(str(MODEL_PATH), MODEL_PATH.stat().st_mtime) if MODEL_PATH.exists() else None
)
boot_slot.empty()

if not isinstance(artifact, dict) or "pipeline" not in artifact:
    st.error(
        "Underwriting model artifact is missing or outdated. "
        "Train it first with `uv run python -m src.train`."
    )
    st.stop()

pipeline = artifact["pipeline"]
report = artifact["report"]
profile = report["profile"]
categories, ranges, choices = (
    profile["categories"],
    profile["ranges"],
    profile["choices"],
)
baseline = profile["baseline"]
test = report["test_metrics"]


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def label(feature: str) -> str:
    return feature.replace("_", " ")


def fmt_value(value) -> str:
    if isinstance(value, str):
        return html.escape(value)
    return f"{value:,.2f}" if abs(value) < 10 and value != int(value) else f"{value:,.0f}"


def kpi(title: str, value: str, hint: str) -> str:
    return (
        f'<div class="kpi-card"><div class="kpi-label">{title}</div>'
        f'<div class="kpi-value">{value}</div><div class="kpi-hint">{hint}</div></div>'
    )


def nearest_index(options: list[float], target: float) -> int:
    return min(range(len(options)), key=lambda i: abs(options[i] - target))


def pick(title: str, column: str) -> str:
    options = categories[column]
    return st.selectbox(title, options, index=options.index(baseline[column]))


def money(title: str, column: str, step: float, minimum: float = 0.0) -> float:
    default = max(minimum, round(baseline[column] / step) * step)
    return st.number_input(title, min_value=minimum, value=float(default), step=step)


# --------------------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------------------
def pill(title: str, value: float, desc: str) -> str:
    return (
        f'<div class="sb-pill"><div class="sb-pill-val">{value:.2f}</div>'
        f'<div class="sb-pill-title">{title}</div><div class="sb-pill-desc">{desc}</div></div>'
    )


with st.sidebar:
    st.markdown(
        '<div class="sb-brand"><div class="sb-brand-row">'
        '<svg width="24" height="24" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<rect x="4" y="4" width="56" height="56" rx="16" fill="#0f172a" stroke="#38bdf8" stroke-width="2.6"/>'
        '<path d="M32 16L45 21.5V31.5C45 40 39.5 47.5 32 50C24.5 47.5 19 40 19 31.5V21.5L32 16Z" '
        'stroke="#34d399" stroke-width="2.6"/></svg>'
        '<div><div class="sb-title">CreditWise</div><div class="sb-sub">ML Credit Underwriting</div></div>'
        '</div><div class="sb-accent-line"></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sb-card"><div class="sb-heading">Quick Flow</div>'
        '<div class="sb-step"><span class="sb-num">1</span><span>Fill applicant &amp; loan fields</span></div>'
        '<div class="sb-step"><span class="sb-num">2</span><span>Run eligibility evaluation</span></div>'
        '<div class="sb-step"><span class="sb-num">3</span><span>Review drivers &amp; risk ratios</span></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sb-card"><div class="sb-heading">Held-out Test Metrics</div>'
        '<div class="sb-metric-grid">'
        + pill("ROC-AUC", test["roc_auc"], "Ranking power")
        + pill("Precision", test["precision"], "Low default risk")
        + pill("Recall", test["recall"], "Eligible reach")
        + pill("F1-Score", test["f1"], "Balanced fit")
        + "</div></div>",
        unsafe_allow_html=True,
    )
    st.caption(f"Model: {label(report['model_name'])} · n={test['n']} unseen applicants")

# --------------------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------------------
st.markdown(
    '<div class="hero-banner"><div class="hero-top">'
    '<svg class="hero-svg" width="42" height="42" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="CreditWise Emblem">'
    '<defs><linearGradient id="cwGrad" x1="6" y1="6" x2="58" y2="58" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#38bdf8"/><stop offset="100%" stop-color="#10b981"/></linearGradient></defs>'
    '<rect x="4" y="4" width="56" height="56" rx="16" fill="#0f172a" stroke="url(#cwGrad)" stroke-width="2.2"/>'
    '<path d="M32 15L46 21V31.5C46 40.6 40.1 48.8 32 51.5C23.9 48.8 18 40.6 18 31.5V21L32 15Z" '
    'stroke="url(#cwGrad)" stroke-width="2.4" fill="rgba(56, 189, 248, 0.08)"/>'
    '<path d="M25.5 32.5L30 37L39 27.5" stroke="#34d399" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/></svg>'
    '<div><span class="hero-badge">Credit Risk &amp; Underwriting</span>'
    '<h1 class="hero-title">CreditWise Loan System</h1>'
    '<p class="hero-subtitle">Real-time loan eligibility assessment powered by a leakage-free '
    "Machine Learning pipeline.</p></div></div></div>",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------------------
# Application form
# --------------------------------------------------------------------------------------
main_left, main_right = st.columns([1.35, 0.95], gap="medium")

with main_left, st.form("creditwise_application_form"):
    st.markdown(
        '<div class="section-tag">01 · Applicant &amp; Household</div>',
        unsafe_allow_html=True,
    )
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        gender = pick("Gender", "Gender")
        age = st.number_input("Age", min_value=18, max_value=80, value=int(baseline["Age"]))
    with col2:
        marital_status = pick("Marital Status", "Marital_Status")
        dependents = st.selectbox(
            "Dependents",
            choices["Dependents"],
            index=nearest_index(choices["Dependents"], baseline["Dependents"]),
            format_func=lambda v: f"{v:.0f}",
        )
    with col3:
        education_level = pick("Education Level", "Education_Level")
        employment_status = pick("Employment Status", "Employment_Status")
    with col4:
        employer_category = pick("Employer Category", "Employer_Category")
        property_area = pick("Property Area", "Property_Area")

    st.markdown(
        '<div class="section-tag">02 · Financial &amp; Credit</div>',
        unsafe_allow_html=True,
    )
    col5, col6, col7, col8 = st.columns(4)
    with col5:
        applicant_income = money("Applicant Income", "Applicant_Income", 500.0)
        coapplicant_income = money("Coapplicant Income", "Coapplicant_Income", 500.0)
    with col6:
        credit_score = st.slider(
            "Credit Score",
            min_value=300,
            max_value=850,
            value=int(round(baseline["Credit_Score"])),
        )
        dti_ratio = st.slider(
            "DTI Ratio",
            min_value=0.0,
            max_value=1.0,
            value=round(baseline["DTI_Ratio"], 2),
            step=0.01,
        )
    with col7:
        savings = money("Savings", "Savings", 500.0)
        collateral_value = money("Collateral Value", "Collateral_Value", 1000.0)
    with col8:
        existing_loans = st.number_input(
            "Existing Loans",
            min_value=0,
            max_value=10,
            value=int(round(baseline["Existing_Loans"])),
        )
        loan_purpose = pick("Loan Purpose", "Loan_Purpose")

    st.markdown(
        '<div class="section-tag">03 · Requested Loan Terms</div>',
        unsafe_allow_html=True,
    )
    col9, col10, col11 = st.columns([1, 1, 1.25])
    with col9:
        loan_amount = money("Loan Amount", "Loan_Amount", 500.0, minimum=500.0)
    with col10:
        loan_term = st.selectbox(
            "Loan Term (Mos)",
            choices["Loan_Term"],
            index=nearest_index(choices["Loan_Term"], baseline["Loan_Term"]),
            format_func=lambda v: f"{v:.0f}",
        )
    with col11:
        st.markdown('<div class="submit-spacer"></div>', unsafe_allow_html=True)
        submitted = st.form_submit_button("Evaluate Loan Application")

if submitted:
    st.session_state["applicant"] = {
        "Applicant_Income": float(applicant_income),
        "Coapplicant_Income": float(coapplicant_income),
        "Employment_Status": employment_status,
        "Age": float(age),
        "Marital_Status": marital_status,
        "Dependents": float(dependents),
        "Credit_Score": float(credit_score),
        "Existing_Loans": float(existing_loans),
        "DTI_Ratio": float(dti_ratio),
        "Savings": float(savings),
        "Collateral_Value": float(collateral_value),
        "Loan_Amount": float(loan_amount),
        "Loan_Term": float(loan_term),
        "Loan_Purpose": loan_purpose,
        "Property_Area": property_area,
        "Education_Level": education_level,
        "Gender": gender,
        "Employer_Category": employer_category,
    }


# --------------------------------------------------------------------------------------
# Assessment result
# --------------------------------------------------------------------------------------
def render_result(values: dict, cutoff: float) -> None:
    applicant = pd.DataFrame([{c: values[c] for c in RAW_FEATURES}])
    probability = float(pipeline.predict_proba(applicant)[0, 1]) * 100
    approved = probability >= cutoff * 100

    icon = (
        '<circle cx="12" cy="12" r="10" stroke="#34d399" stroke-width="2.2"/>'
        '<path d="M7.5 12.5L10.5 15.5L16.5 9.5" stroke="#34d399" stroke-width="2.4" '
        'stroke-linecap="round" stroke-linejoin="round"/>'
        if approved
        else '<circle cx="12" cy="12" r="10" stroke="#f87171" stroke-width="2.2"/>'
        '<path d="M9 9L15 15M15 9L9 15" stroke="#f87171" stroke-width="2.4" stroke-linecap="round"/>'
    )
    st.markdown(
        f'<div class="{"decision-approved" if approved else "decision-rejected"}">'
        f'<div class="decision-header"><svg width="22" height="22" viewBox="0 0 24 24" fill="none">{icon}</svg>'
        f"<span>{'Loan Approved' if approved else 'Loan Rejected'}</span></div>"
        f'<div class="decision-sub">Estimated approval probability: <strong>{probability:.1f}%</strong>'
        f" · approval cut-off {cutoff:.0%}</div></div>",
        unsafe_allow_html=True,
    )
    st.progress(round(probability))

    income = values["Applicant_Income"] + values["Coapplicant_Income"]
    amount, term = values["Loan_Amount"], values["Loan_Term"]
    ratio = amount / income if income > 0 else 0.0
    payment_ratio = (amount / term) / income if income > 0 and term > 0 else 0.0
    savings_cover = values["Savings"] / amount if amount > 0 else 0.0
    row1, row2 = st.columns(2), st.columns(2)
    row1[0].markdown(
        kpi("Combined Income", f"{income:,.0f}", "Applicant + Coapplicant"),
        unsafe_allow_html=True,
    )
    row1[1].markdown(
        kpi("Loan / Income", f"{ratio:.2f}x", "Requested loan vs. income"),
        unsafe_allow_html=True,
    )
    row2[0].markdown(
        kpi("Payment / Income", f"{payment_ratio:.1%}", "Monthly principal vs. income"),
        unsafe_allow_html=True,
    )
    row2[1].markdown(
        kpi("Savings Cover", f"{savings_cover:.0%}", "Savings vs. requested loan"),
        unsafe_allow_html=True,
    )

    impacts = explain_prediction(pipeline, applicant, baseline)
    shown = impacts[impacts["impact"].abs() >= 1.0].head(5)
    rows = "".join(
        f'<div class="drv-row"><span>{label(r.feature)} · {fmt_value(r.value)}</span>'
        f'<span class="{"drv-up" if r.impact > 0 else "drv-down"}">{r.impact:+.1f} pts</span></div>'
        for r in shown.itertuples()
    )
    if not rows:
        rows = '<div class="drv-row"><span>No single input moves this decision by 1+ points.</span></div>'
    st.markdown(
        '<div class="drv-card"><div class="drv-title">Decision Drivers</div>'
        + rows
        + '<div class="drv-note">Change in approval probability vs. a typical applicant.</div></div>',
        unsafe_allow_html=True,
    )

    outside = [
        label(c) for c in NUMERIC_FEATURES if not ranges[c]["min"] <= values[c] <= ranges[c]["max"]
    ]
    if outside:
        st.markdown(
            '<div class="warn-note">⚠ Outside the training range: '
            + ", ".join(outside)
            + ". Treat this prediction with extra caution.</div>",
            unsafe_allow_html=True,
        )


with main_right:
    st.markdown('<div class="section-tag">04 · Assessment Result</div>', unsafe_allow_html=True)
    appetite = st.select_slider(
        "Risk appetite (approval cut-off)",
        options=list(RISK_APPETITE),
        value="Balanced",
        help="Strict approves only high-confidence applicants (cut-off 70%); Lenient approves at 30%.",
    )
    if "applicant" in st.session_state:
        render_result(st.session_state["applicant"], RISK_APPETITE[appetite])
    else:
        st.markdown(
            '<div class="result-placeholder">Fill in the applicant details and click '
            "<strong>Evaluate Loan Application</strong> to view eligibility, approval probability, "
            "decision drivers, and financial ratios.</div>",
            unsafe_allow_html=True,
        )

# --------------------------------------------------------------------------------------
# Model insights
# --------------------------------------------------------------------------------------
with st.expander("Model insights & validation"):
    left, right = st.columns(2)
    with left:
        st.markdown("**What drives approvals** (permutation importance, drop in ROC-AUC)")
        top = report["importance"].head(8).assign(feature=lambda d: d["feature"].map(label))
        st.bar_chart(
            top.set_index("feature")["importance"].clip(lower=0),
            horizontal=True,
            color="#38bdf8",
        )
    with right:
        st.markdown("**Model comparison** (5-fold cross-validation on the training split)")
        cv = report["cv_results"].rename(
            columns={
                "model": "Model",
                "roc_auc": "ROC-AUC",
                "average_precision": "Avg precision",
                "f1": "F1",
                "precision": "Precision",
                "recall": "Recall",
                "brier": "Brier (lower is better)",
            }
        )
        cv["Model"] = cv["Model"].map(label)
        st.dataframe(cv.round(3), hide_index=True, width="stretch")
        cm = test["confusion"]
        st.caption(
            f"Held-out test (n={test['n']}): accuracy {test['accuracy']:.1%}, "
            f"{cm['tp']} approvals caught, {cm['fp']} false approvals, {cm['fn']} missed eligible. "
            f"The shipped model is refit on all {report['dataset']['labeled_rows']} labeled applicants."
        )

st.caption(
    "Educational demo trained on a small public dataset. Not financial advice and not a real "
    "lending decision."
)
