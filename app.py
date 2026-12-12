import os
import time

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="CreditWise Loan System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Dark fintech theme with 100%-zoom desktop balance + mobile responsiveness
st.markdown(
    """
    <style>
    @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(8px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @keyframes subtlePulse {
        0%, 100% { box-shadow: 0 0 0 0 rgba(56, 189, 248, 0.18); }
        50% { box-shadow: 0 0 18px 2px rgba(56, 189, 248, 0.12); }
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
        padding-top: 0.85rem !important;
        padding-bottom: 1rem !important;
        padding-left: 1.5rem !important;
        padding-right: 1.5rem !important;
        max-width: 100% !important;
    }

    div[data-testid="stVerticalBlock"] {
        gap: 0.45rem;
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
        padding: 0.85rem 1.2rem;
        margin-bottom: 0.65rem;
        animation: fadeSlideUp 0.4s ease-out both, subtlePulse 4.5s ease-in-out infinite;
    }

    .hero-top {
        display: flex;
        align-items: center;
        gap: 0.85rem;
    }

    .hero-svg {
        flex-shrink: 0;
        animation: floatSlow 3.8s ease-in-out infinite;
    }

    .hero-badge {
        display: inline-block;
        font-size: 0.65rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #38bdf8;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.28);
        padding: 0.14rem 0.55rem;
        border-radius: 999px;
        margin-bottom: 0.22rem;
    }

    .hero-title {
        margin: 0;
        font-size: 1.42rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #f8fafc;
        line-height: 1.15;
    }

    .hero-subtitle {
        margin: 0.18rem 0 0 0;
        font-size: 0.84rem;
        color: #94a3b8;
        line-height: 1.3;
    }

    .section-tag {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #38bdf8;
        margin-top: 0.2rem;
        margin-bottom: 0.15rem;
    }

    div[data-testid="stForm"] {
        background: rgba(15, 23, 42, 0.76);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 0.75rem 1rem !important;
        animation: fadeSlideUp 0.45s ease-out both;
    }

    div[data-testid="stForm"] label p,
    .stSelectbox label p,
    .stNumberInput label p,
    .stSlider label p {
        font-size: 0.76rem !important;
        margin-bottom: 0.1rem !important;
    }

    div[data-testid="stForm"] div[data-baseweb="select"] > div,
    div[data-testid="stForm"] div[data-baseweb="input"] > div {
        min-height: 2.15rem !important;
        padding-top: 0.05rem !important;
        padding-bottom: 0.05rem !important;
        font-size: 0.84rem !important;
    }

    .submit-spacer {
        height: 1.35rem;
    }

    .stButton > button,
    div[data-testid="stFormSubmitButton"] > button {
        width: 100%;
        background: linear-gradient(90deg, #0284c7 0%, #0ea5e9 55%, #10b981 100%);
        color: #ffffff !important;
        font-weight: 700;
        font-size: 0.9rem;
        border-radius: 9px;
        padding: 0.5rem 1rem !important;
        min-height: 2.5rem !important;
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

    .result-panel {
        background: rgba(15, 23, 42, 0.76);
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 14px;
        padding: 0.85rem 1rem;
        animation: fadeSlideUp 0.45s ease-out both;
    }

    .result-placeholder {
        background: rgba(15, 23, 42, 0.55);
        border: 1px dashed rgba(56, 189, 248, 0.28);
        border-radius: 14px;
        padding: 1.2rem 1rem;
        text-align: center;
        color: #94a3b8;
        font-size: 0.86rem;
    }

    .decision-approved {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.75), rgba(15, 23, 42, 0.94));
        border: 1px solid rgba(52, 211, 153, 0.45);
        border-left: 5px solid #10b981;
        border-radius: 12px;
        padding: 0.8rem 1rem;
        color: #ecfdf5;
    }

    .decision-rejected {
        background: linear-gradient(135deg, rgba(127, 29, 29, 0.72), rgba(15, 23, 42, 0.94));
        border: 1px solid rgba(248, 113, 113, 0.45);
        border-left: 5px solid #ef4444;
        border-radius: 12px;
        padding: 0.8rem 1rem;
        color: #fef2f2;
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
        margin-top: 0.25rem;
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
        height: 100%;
    }

    .kpi-label {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #94a3b8;
        margin-bottom: 0.2rem;
    }

    .kpi-value {
        font-size: 1.28rem;
        font-weight: 800;
        color: #f8fafc;
        line-height: 1.15;
    }

    .kpi-hint {
        margin-top: 0.2rem;
        font-size: 0.72rem;
        color: #38bdf8;
    }

    /* Mobile responsiveness adjustments */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 0.6rem !important;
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

        .result-panel,
        .result-placeholder {
            padding: 0.8rem;
            border-radius: 12px;
        }

        .decision-header {
            font-size: 1rem;
        }

        .kpi-value {
            font-size: 1.15rem;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = os.path.join("models", "loan_pipeline.joblib")


@st.cache_resource
def load_underwriting_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)


boot_slot = st.empty()
if "engine_booted" not in st.session_state:
    boot_slot.markdown(
        """
        <div class="boot-screen">
            <div class="boot-circle"></div>
            <div class="boot-title">CreditWise Loan System</div>
            <div class="boot-sub">Initializing risk underwriting engine...</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    time.sleep(0.45)
    st.session_state["engine_booted"] = True

pipeline = load_underwriting_model()
boot_slot.empty()

with st.sidebar:
    st.markdown(
        """
        <div class="sb-brand">
            <div class="sb-brand-row">
                <svg width="24" height="24" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <rect x="4" y="4" width="56" height="56" rx="16" fill="#0f172a" stroke="#38bdf8" stroke-width="2.6"/>
                    <path d="M32 16L45 21.5V31.5C45 40 39.5 47.5 32 50C24.5 47.5 19 40 19 31.5V21.5L32 16Z" stroke="#34d399" stroke-width="2.6"/>
                </svg>
                <div>
                    <div class="sb-title">CreditWise</div>
                    <div class="sb-sub">ML Credit Underwriting</div>
                </div>
            </div>
            <div class="sb-accent-line"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sb-card">
            <div class="sb-heading">Quick Flow</div>
            <div class="sb-step"><span class="sb-num">1</span><span>Fill applicant & loan fields</span></div>
            <div class="sb-step"><span class="sb-num">2</span><span>Run eligibility evaluation</span></div>
            <div class="sb-step"><span class="sb-num">3</span><span>Check score & risk ratios</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="sb-card">
            <div class="sb-heading">Risk Metrics</div>
            <div class="sb-metric-grid">
                <div class="sb-pill">
                    <div class="sb-pill-title">ROC-AUC</div>
                    <div class="sb-pill-desc">Ranking power</div>
                </div>
                <div class="sb-pill">
                    <div class="sb-pill-title">Precision</div>
                    <div class="sb-pill-desc">Low default risk</div>
                </div>
                <div class="sb-pill">
                    <div class="sb-pill-title">Recall</div>
                    <div class="sb-pill-desc">Eligible reach</div>
                </div>
                <div class="sb-pill">
                    <div class="sb-pill-title">F1-Score</div>
                    <div class="sb-pill-desc">Balanced fit</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-top">
            <svg class="hero-svg" width="44" height="44" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="CreditWise Emblem">
                <defs>
                    <linearGradient id="cwGrad" x1="6" y1="6" x2="58" y2="58" gradientUnits="userSpaceOnUse">
                        <stop offset="0%" stop-color="#38bdf8"/>
                        <stop offset="100%" stop-color="#10b981"/>
                    </linearGradient>
                </defs>
                <rect x="4" y="4" width="56" height="56" rx="16" fill="#0f172a" stroke="url(#cwGrad)" stroke-width="2.2"/>
                <path d="M32 15L46 21V31.5C46 40.6 40.1 48.8 32 51.5C23.9 48.8 18 40.6 18 31.5V21L32 15Z" stroke="url(#cwGrad)" stroke-width="2.4" fill="rgba(56, 189, 248, 0.08)"/>
                <path d="M25.5 32.5L30 37L39 27.5" stroke="#34d399" stroke-width="2.8" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
            <div>
                <span class="hero-badge">Credit Risk & Underwriting</span>
                <h1 class="hero-title">CreditWise Loan System</h1>
                <p class="hero-subtitle">
                    Real-time loan eligibility assessment powered by a leakage-free Machine Learning pipeline.
                </p>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if pipeline is None:
    st.error(
        "Underwriting model artifact is missing. Run `uv run python src/train.py` first."
    )
    st.stop()

main_left, main_right = st.columns([1.35, 0.95], gap="medium")

with main_left:
    with st.form("creditwise_application_form"):
        st.markdown('<div class="section-tag">01 · Applicant & Household</div>', unsafe_allow_html=True)
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            gender = st.selectbox("Gender", ["Male", "Female"])
            age = st.number_input("Age", min_value=18, max_value=80, value=30)
        with col2:
            marital_status = st.selectbox("Marital Status", ["Married", "Single"])
            dependents = st.selectbox("Dependents", [0.0, 1.0, 2.0, 3.0, 4.0])
        with col3:
            education_level = st.selectbox("Education Level", ["Graduate", "Not Graduate"])
            employment_status = st.selectbox(
                "Employment Status", ["Salaried", "Self-employed", "Unemployed"]
            )
        with col4:
            employer_category = st.selectbox(
                "Employer Category",
                ["Private", "Government", "MNC", "Business", "Unemployed"],
            )
            property_area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

        st.markdown('<div class="section-tag">02 · Financial & Credit</div>', unsafe_allow_html=True)
        col5, col6, col7, col8 = st.columns(4)
        with col5:
            applicant_income = st.number_input(
                "Applicant Income", min_value=0.0, value=8000.0, step=500.0
            )
            coapplicant_income = st.number_input(
                "Coapplicant Income", min_value=0.0, value=1500.0, step=500.0
            )
        with col6:
            credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=680)
            dti_ratio = st.slider(
                "DTI Ratio", min_value=0.0, max_value=1.0, value=0.30, step=0.01
            )
        with col7:
            savings = st.number_input("Savings", min_value=0.0, value=10000.0, step=500.0)
            collateral_value = st.number_input(
                "Collateral Value", min_value=0.0, value=20000.0, step=1000.0
            )
        with col8:
            existing_loans = st.number_input(
                "Existing Loans", min_value=0, max_value=10, value=1
            )
            loan_purpose = st.selectbox(
                "Loan Purpose", ["Home", "Car", "Business", "Personal", "Education"]
            )

        st.markdown('<div class="section-tag">03 · Requested Loan Terms</div>', unsafe_allow_html=True)
        col9, col10, col11 = st.columns([1, 1, 1.25])
        with col9:
            loan_amount = st.number_input(
                "Loan Amount", min_value=500.0, value=15000.0, step=500.0
            )
        with col10:
            loan_term = st.selectbox(
                "Loan Term (Mos)", [12.0, 24.0, 36.0, 48.0, 60.0, 72.0, 84.0], index=4
            )
        with col11:
            st.markdown('<div class="submit-spacer"></div>', unsafe_allow_html=True)
            submitted = st.form_submit_button("Evaluate Loan Application")

with main_right:
    if submitted:
        input_df = pd.DataFrame(
            [
                {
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
            ]
        )

        prediction = pipeline.predict(input_df)[0]
        raw_prob = float(pipeline.predict_proba(input_df)[0][1] * 100)
        approval_prob = max(0.0, min(100.0, raw_prob))
        combined_income = float(applicant_income) + float(coapplicant_income)
        loan_to_income = (float(loan_amount) / combined_income) if combined_income > 0 else 0.0

        st.markdown('<div class="result-panel">', unsafe_allow_html=True)
        st.markdown('<div class="section-tag">04 · Assessment Result</div>', unsafe_allow_html=True)

        if prediction == 1:
            st.markdown(
                f"""
                <div class="decision-approved">
                    <div class="decision-header">
                        <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
                            <circle cx="12" cy="12" r="10" stroke="#34d399" stroke-width="2.2"/>
                            <path d="M7.5 12.5L10.5 15.5L16.5 9.5" stroke="#34d399" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
                        </svg>
                        <span>Loan Approved</span>
                    </div>
                    <div class="decision-sub">
                        Estimated approval probability: <strong>{approval_prob:.2f}%</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="decision-rejected">
                    <div class="decision-header">
                        <svg width="22" height="22" viewBox="0 0 24 24" fill="none">
                            <circle cx="12" cy="12" r="10" stroke="#f87171" stroke-width="2.2"/>
                            <path d="M9 9L15 15M15 9L9 15" stroke="#f87171" stroke-width="2.4" stroke-linecap="round"/>
                        </svg>
                        <span>Loan Rejected</span>
                    </div>
                    <div class="decision-sub">
                        Estimated approval probability: <strong>{approval_prob:.2f}%</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 0.35rem;'></div>", unsafe_allow_html=True)
        st.progress(round(approval_prob))
        st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)

        m1, m2 = st.columns(2)
        with m1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Combined Income</div>
                    <div class="kpi-value">{combined_income:,.0f}</div>
                    <div class="kpi-hint">Applicant + Coapplicant</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Loan / Income Ratio</div>
                    <div class="kpi-value">{loan_to_income:.2f}x</div>
                    <div class="kpi-hint">Requested loan vs. income</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.markdown(
            """
            <div class="result-placeholder">
                <div class="section-tag">04 · Assessment Result</div>
                <p style="margin: 0.5rem 0 0 0;">
                    Applicant details bhar kar <strong>Evaluate Loan Application</strong> par click karein—decision, approval probability, aur financial ratios yahin dikhenge.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )