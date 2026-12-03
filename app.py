import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Eligibility Predictor", page_icon="🏦", layout="centered")

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


@st.cache_resource
def load_artifacts():
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    with open(MODELS_DIR / "feature_columns.json") as f:
        feature_cols = json.load(f)
    with open(MODELS_DIR / "best_model_info.json") as f:
        model_info = json.load(f)
    return model, scaler, feature_cols, model_info


st.title("🏦 Automated Loan Eligibility Prediction")
st.caption("Supervised Machine Learning Credit Risk Assessment (US & Canada Loan Dataset)")

try:
    model, scaler, feature_cols, model_info = load_artifacts()
    st.info(
        f"**Active Model:** {model_info['best_model_name']} | "
        f"**Accuracy:** {model_info['accuracy']:.2%} | "
        f"**ROC-AUC:** {model_info['roc_auc']:.4f}"
    )
except FileNotFoundError:
    st.error("Model artifacts not found. Run notebooks 01 through 04 first.")
    st.stop()

with st.form("loan_form"):
    col1, col2 = st.columns(2)
    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=32)
        occupation_status = st.selectbox("Occupation Status", ["Employed", "Self-Employed", "Student"])
        years_employed = st.number_input("Years Employed", min_value=0.0, max_value=60.0, value=5.0, step=0.5)
        annual_income = st.number_input("Annual Income ($)", min_value=1000, max_value=1000000, value=60000, step=1000)
        savings_assets = st.number_input("Savings & Assets ($)", min_value=0, max_value=5000000, value=10000, step=500)
        current_debt = st.number_input("Current Debt ($)", min_value=0, max_value=1000000, value=8000, step=500)
        credit_score = st.slider("Credit Score", min_value=300, max_value=850, value=700)
        credit_history_years = st.number_input("Credit History (Years)", min_value=0.0, max_value=60.0, value=6.0, step=0.5)

    with col2:
        defaults_on_file = st.selectbox("Prior Defaults on File?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
        delinquencies_last_2yrs = st.number_input("Delinquencies (Last 2 Yrs)", min_value=0, max_value=20, value=0)
        derogatory_marks = st.number_input("Derogatory Marks", min_value=0, max_value=20, value=0)
        product_type = st.selectbox("Product Type", ["Personal Loan", "Credit Card", "Line of Credit"])
        loan_intent = st.selectbox(
            "Loan Intent",
            ["Debt Consolidation", "Home Improvement", "Business", "Education", "Personal", "Medical"],
        )
        loan_amount = st.number_input("Requested Loan Amount ($)", min_value=500, max_value=500000, value=15000, step=500)
        interest_rate = st.number_input("Interest Rate (%)", min_value=1.0, max_value=40.0, value=11.5, step=0.1)

    submitted = st.form_submit_button("Predict Loan Eligibility", use_container_width=True)

if submitted:
    debt_to_income = round(current_debt / max(annual_income, 1), 3)
    loan_to_income = round(loan_amount / max(annual_income, 1), 3)
    payment_to_income = round((loan_amount * (interest_rate / 100.0) / 12.0) / max(annual_income / 12.0, 1), 3)

    raw_row = pd.DataFrame([{
        "age": age,
        "occupation_status": occupation_status,
        "years_employed": years_employed,
        "annual_income": annual_income,
        "credit_score": credit_score,
        "credit_history_years": credit_history_years,
        "savings_assets": savings_assets,
        "current_debt": current_debt,
        "defaults_on_file": defaults_on_file,
        "delinquencies_last_2yrs": delinquencies_last_2yrs,
        "derogatory_marks": derogatory_marks,
        "product_type": product_type,
        "loan_intent": loan_intent,
        "loan_amount": loan_amount,
        "interest_rate": interest_rate,
        "debt_to_income_ratio": debt_to_income,
        "loan_to_income_ratio": loan_to_income,
        "payment_to_income_ratio": payment_to_income,
    }])

    encoded = pd.get_dummies(raw_row, columns=["occupation_status", "product_type", "loan_intent"], dtype=int)
    encoded = encoded.reindex(columns=feature_cols, fill_value=0)

    X_input = scaler.transform(encoded) if model_info.get("uses_scaled", False) else encoded
    pred = int(model.predict(X_input)[0])
    prob = float(model.predict_proba(X_input)[0][1])

    st.divider()
    if pred == 1:
        st.success(f"### ✅ Approved (Approval Probability: {prob:.1%})")
    else:
        st.error(f"### ❌ Rejected (Approval Probability: {prob:.1%})")

    st.caption(f"Computed Ratios — DTI: {debt_to_income:.3f} | Loan-to-Income: {loan_to_income:.3f}")
