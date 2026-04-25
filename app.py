import pickle
import numpy as np
import pandas as pd
import streamlit as st

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="CreditWise Loan System",
    layout="centered"
)

# ── Load pkl files ────────────────────────────────────────────────
@st.cache_resource
def load_model_artifacts():
    with open(r"C:\Users\mridu\OneDrive\Desktop\coding\projects_apna_college\creditwise_loan_system(minor_1)\naive_bayes_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(r"C:\Users\mridu\OneDrive\Desktop\coding\projects_apna_college\creditwise_loan_system(minor_1)\scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    with open(r"C:\Users\mridu\OneDrive\Desktop\coding\projects_apna_college\creditwise_loan_system(minor_1)\onehot_encoder.pkl", "rb") as f:
        onehot = pickle.load(f)
    with open(r"C:\Users\mridu\OneDrive\Desktop\coding\projects_apna_college\creditwise_loan_system(minor_1)\feature_cols.pkl", "rb") as f:
        feature_cols = pickle.load(f)
    return model, scaler, onehot, feature_cols

model, scaler, onehot, feature_cols = load_model_artifacts()

OHE_COLS = [
    "Employment_Status", "Marital_Status", "Loan_Purpose",
    "Property_Area", "Gender", "Employer_Category"
]

# ── CSS ───────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Serif+Display&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

#MainMenu, footer, header { visibility: hidden; }

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 860px;
}

/* ── Hero ── */
.hero {
    background: linear-gradient(135deg, #0f2443 0%, #1a3a6b 60%, #1e5799 100%);
    border-radius: 20px;
    padding: 2.5rem 2.8rem;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -50px; right: -50px;
    width: 220px; height: 220px;
    border-radius: 50%;
    background: rgba(255,255,255,0.04);
}
.hero::after {
    content: '';
    position: absolute;
    bottom: -70px; left: 35%;
    width: 260px; height: 260px;
    border-radius: 50%;
    background: rgba(255,255,255,0.03);
}
.hero-badge {
    display: inline-block;
    background: rgba(255,255,255,0.1);
    color: #93c5fd;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    padding: 0.28rem 0.85rem;
    border-radius: 20px;
    margin-bottom: 1rem;
    border: 1px solid rgba(147,197,253,0.2);
}
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 2.5rem;
    color: #ffffff;
    line-height: 1.18;
    margin: 0 0 0.65rem 0;
}
.hero-sub {
    color: #bfdbfe;
    font-size: 0.92rem;
    font-weight: 400;
    margin: 0;
    opacity: 0.88;
}

/* ── Section cards ── */
.card {
    background: #ffffff;
    border: 1px solid #e4eaf4;
    border-radius: 16px;
    padding: 1.5rem 1.8rem 1.2rem;
    margin-bottom: 1rem;
    box-shadow: 0 1px 8px rgba(15,36,67,0.05);
}
.card-title {
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #1a3a6b;
    margin-bottom: 1rem;
    padding-bottom: 0.7rem;
    border-bottom: 1px solid #eef1f8;
}

/* ── Labels ── */
div[data-testid="stSelectbox"] label,
div[data-testid="stNumberInput"] label,
div[data-testid="stSlider"] label {
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    color: #374151 !important;
}

/* ── Select & Input borders ── */
div[data-testid="stSelectbox"] > div > div {
    border-radius: 10px !important;
    border-color: #d1dae8 !important;
    font-size: 0.88rem !important;
}
div[data-testid="stNumberInput"] input {
    border-radius: 10px !important;
    border-color: #d1dae8 !important;
    font-size: 0.88rem !important;
}

/* ── Slider accent ── */
div[data-testid="stSlider"] > div > div > div > div {
    background: #1a3a6b !important;
}

/* ── Predict button ── */
div[data-testid="stButton"] > button {
    width: 100%;
    background: linear-gradient(135deg, #0f2443 0%, #1e5799 100%);
    color: white;
    font-family: 'DM Sans', sans-serif;
    font-size: 1rem;
    font-weight: 600;
    letter-spacing: 0.04em;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    border: none;
    box-shadow: 0 4px 16px rgba(15,36,67,0.28);
    transition: all 0.2s ease;
}
div[data-testid="stButton"] > button:hover {
    background: linear-gradient(135deg, #1a3a6b 0%, #2563eb 100%);
    box-shadow: 0 6px 22px rgba(15,36,67,0.38);
    transform: translateY(-1px);
}

/* ── Result ── */
.result-box {
    border-radius: 16px;
    padding: 2rem 2rem 1.6rem;
    text-align: center;
    margin: 1.4rem 0 0.5rem;
}
.result-approve {
    background: linear-gradient(160deg, #f0fdf4 0%, #dcfce7 100%);
    border: 2px solid #16a34a;
}
.result-reject {
    background: linear-gradient(160deg, #fff7f7 0%, #fee2e2 100%);
    border: 2px solid #dc2626;
}
.result-icon  { font-size: 3rem; line-height: 1; margin-bottom: 0.5rem; }
.result-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.9rem;
    margin-bottom: 0.25rem;
}
.result-approve .result-title { color: #15803d; }
.result-reject  .result-title { color: #991b1b; }
.result-desc { font-size: 0.87rem; font-weight: 400; }
.result-approve .result-desc { color: #166534; }
.result-reject  .result-desc { color: #b91c1c; }

/* ── Probability pills ── */
.pills {
    display: flex;
    gap: 0.8rem;
    justify-content: center;
    margin-top: 1.2rem;
}
.pill {
    flex: 1; max-width: 180px;
    background: rgba(255,255,255,0.7);
    border: 1px solid rgba(0,0,0,0.07);
    border-radius: 12px;
    padding: 0.75rem 1rem;
    text-align: center;
    backdrop-filter: blur(4px);
}
.pill-label {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #6b7280;
    margin-bottom: 0.25rem;
}
.pill-value {
    font-family: 'DM Serif Display', serif;
    font-size: 1.65rem;
    color: #0f2443;
}

/* ── Footer ── */
.footer {
    text-align: center;
    color: #9ca3af;
    font-size: 0.75rem;
    margin-top: 2rem;
    padding-top: 1rem;
    border-top: 1px solid #f1f5f9;
    letter-spacing: 0.02em;
}
</style>
""", unsafe_allow_html=True)

# ── Hero Banner ───────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <div class="hero-title">CreditWise Loan<br>Approval System</div>
    <p class="hero-sub">Enter applicant details below to instantly check loan eligibility</p>
</div>
""", unsafe_allow_html=True)

# ── Section: Personal ─────────────────────────────────────────────
st.markdown('<div class="card"><div class="card-title">👤 &nbsp;Personal Information</div>', unsafe_allow_html=True)
c1, c2, c3 = st.columns(3)
with c1:
    gender     = st.selectbox("Gender",            ["Female", "Male"])
    education  = st.selectbox("Education Level",   ["Graduate", "Not Graduate"])
with c2:
    marital    = st.selectbox("Marital Status",    ["Married", "Single"])
    employment = st.selectbox("Employment Status", ["Salaried", "Self-employed", "Contract", "Unemployed"])
with c3:
    employer   = st.selectbox("Employer Category", ["Business", "Government", "MNC", "Private", "Unemployed"])
    dependents = st.number_input("Dependents", min_value=0, max_value=10, value=0, step=1)
st.markdown('</div>', unsafe_allow_html=True)

# ── Section: Financial ────────────────────────────────────────────
st.markdown('<div class="card"><div class="card-title">💰 &nbsp;Financial Information</div>', unsafe_allow_html=True)
c4, c5, c6 = st.columns(3)
with c4:
    age          = st.number_input("Age",                     min_value=18, max_value=80, value=30)
    app_income   = st.number_input("Applicant Income (₹)",    min_value=0,  value=50000, step=1000)
    coapp_income = st.number_input("Co-applicant Income (₹)", min_value=0,  value=0,     step=1000)
with c5:
    credit_score   = st.slider("Credit Score", 300, 900, 700)
    dti_ratio      = st.slider("DTI Ratio",    0.0, 1.0, 0.3, step=0.01)
    existing_loans = st.number_input("Existing Loans", min_value=0, max_value=20, value=0, step=1)
with c6:
    savings    = st.number_input("Savings (₹)",          min_value=0, value=100000, step=5000)
    collateral = st.number_input("Collateral Value (₹)", min_value=0, value=0,      step=5000)
st.markdown('</div>', unsafe_allow_html=True)

# ── Section: Loan ─────────────────────────────────────────────────
st.markdown('<div class="card"><div class="card-title">🏠 &nbsp;Loan Information</div>', unsafe_allow_html=True)
c7, c8, c9 = st.columns(3)
with c7:
    loan_purpose  = st.selectbox("Loan Purpose",  ["Business", "Car", "Education", "Home", "Personal"])
with c8:
    property_area = st.selectbox("Property Area", ["Rural", "Semiurban", "Urban"])
with c9:
    loan_amount = st.number_input("Loan Amount (₹)",    min_value=0, value=200000, step=10000)
    loan_term   = st.number_input("Loan Term (months)", min_value=1, max_value=360, value=60, step=1)
st.markdown('</div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Predict ───────────────────────────────────────────────────────
if st.button("🔍  Check Loan Eligibility"):

    edu_map     = {"Graduate": 0, "Not Graduate": 1}
    edu_encoded = edu_map[education]

    base = {
        "Applicant_Income":   app_income,
        "Coapplicant_Income": coapp_income,
        "Age":                age,
        "Dependents":         dependents,
        "Existing_Loans":     existing_loans,
        "Savings":            savings,
        "Collateral_Value":   collateral,
        "Loan_Amount":        loan_amount,
        "Loan_Term":          loan_term,
        "Education_Level":    edu_encoded,
        "DTI_Ratio_sq":       dti_ratio ** 2,
        "Credit_Score_sq":    credit_score ** 2,
    }

    ohe_input = pd.DataFrame([{
        "Employment_Status": employment,
        "Marital_Status":    marital,
        "Loan_Purpose":      loan_purpose,
        "Property_Area":     property_area,
        "Gender":            gender,
        "Employer_Category": employer,
    }])
    ohe_result = onehot.transform(ohe_input)
    ohe_df     = pd.DataFrame(ohe_result, columns=onehot.get_feature_names_out(OHE_COLS))
    for col in ohe_df.columns:
        base[col] = ohe_df[col].values[0]

    input_df     = pd.DataFrame([base]).reindex(columns=feature_cols, fill_value=0)
    input_scaled = scaler.transform(input_df)
    prediction   = model.predict(input_scaled)[0]
    probability  = model.predict_proba(input_scaled)[0]

    if prediction == 1:
        st.markdown(f"""
        <div class="result-box result-approve">
            <div class="result-icon">✅</div>
            <div class="result-title">Loan Approved</div>
            <div class="result-desc">This application meets the eligibility criteria</div>
            <div class="pills">
                <div class="pill">
                    <div class="pill-label">Approval Chance</div>
                    <div class="pill-value">{probability[1]*100:.1f}%</div>
                </div>
                <div class="pill">
                    <div class="pill-label">Rejection Chance</div>
                    <div class="pill-value">{probability[0]*100:.1f}%</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown(f"""
        <div class="result-box result-reject">
            <div class="result-icon">❌</div>
            <div class="result-title">Loan Rejected</div>
            <div class="result-desc">This application does not meet the eligibility criteria</div>
            <div class="pills">
                <div class="pill">
                    <div class="pill-label">Approval Chance</div>
                    <div class="pill-value">{probability[1]*100:.1f}%</div>
                </div>
                <div class="pill">
                    <div class="pill-label">Rejection Chance</div>
                    <div class="pill-value">{probability[0]*100:.1f}%</div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────
st.markdown("""""", unsafe_allow_html=True)