import streamlit as st
import pandas as pd
import pickle

# Set up page configurations
st.set_page_config(page_title="AI Loan Approval Predictor", layout="centered")

st.title("🏦 AI Loan Approval Predictor Dashboard")
st.write("Adjust applicant parameters below to predict automated loan approvals in real-time.")

# 1. Add gzip import right at the very top of app.py
import gzip

# 2. Update the load function to read the compressed file
@st.cache_resource
def load_artifacts():
    with gzip.open("LoanClassifier.pkl.gz", "rb") as f:
        return pickle.load(f)

artifacts = load_artifacts()
model = artifacts["model"]
preprocessor = artifacts["preprocessor"]

st.sidebar.header("👤 Applicant Demographics")
age = st.sidebar.slider("Age", 18, 100, 25)
gender = st.sidebar.selectbox("Gender", ["male", "female"])

# 1. FIXED: Changed to match your exact Excel dataset options ('High Schoc', 'Bachelor')
education = st.sidebar.selectbox("Education Level", ["High Schoc", "Associate", "Bachelor", "Master"])
income = st.sidebar.number_input("Annual Income ($)", min_value=0, value=500000, step=1000)
emp_exp = st.sidebar.slider("Employment Experience (Years)", 0, 50, 16)

st.sidebar.header("💰 Loan Request Details")
loan_amnt = st.sidebar.number_input("Requested Loan Amount ($)", min_value=0, value=10000, step=500)
int_rate = st.sidebar.slider("Loan Interest Rate (%)", 5.0, 25.0, 9.3, step=0.1)
cred_hist = st.sidebar.slider("Credit History Length (Years)", 0, 30, 30)
credit_score = st.sidebar.slider("Credit Score", 300, 850, 850)

# 2. FIXED: Keeps exact uppercase formatting required by the preprocessor
home_ownership = st.sidebar.selectbox("Home Ownership Status", ["OWN", "MORTGAGE", "RENT"])
loan_intent = st.sidebar.selectbox("Purpose of Loan", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"])
past_default = st.sidebar.selectbox("Has Previous Default History?", ["No", "Yes"])

# Automatically calculate dependent feature metrics
loan_percent_income = round(loan_amnt / max(income, 1), 2)

# 2. Build input dataframe matching model structure
input_data = {
    "person_age": age,
    "person_income": income,
    "person_emp_exp": emp_exp,
    "loan_amnt": loan_amnt,
    "loan_int_rate": int_rate,
    "loan_percent_income": loan_percent_income,
    "cb_person_cred_hist_length": cred_hist,
    "credit_score": credit_score,
    "person_gender": gender,
    "person_education": education,
    "person_home_ownership": home_ownership,
    "loan_intent": loan_intent,
    "previous_loan_defaults_on_file": past_default,
}

df_input = pd.DataFrame([input_data])

# 3. Create prediction button trigger interface
st.write("---")
st.subheader("📋 Current Application Summary Data")
st.dataframe(df_input)

if st.button("⚡ Evaluate Application Risk"):
    # Preprocess the variables
    processed_features = preprocessor.transform(df_input)
    
    # Run prediction processes
    prediction = model.predict(processed_features)[0]
    probability = model.predict_proba(processed_features)[0][1]
    
    st.write("---")
    if prediction == 1:
        st.success(f"🎉 **Application Result: APPROVED**")
        st.info(f"📈 **Approval Confidence Score:** {probability * 100:.2f}%")
    else:
        st.error(f"❌ **Application Result: REJECTED**")
        st.warning(f"📉 **Approval Confidence Score:** {probability * 100:.2f}% (Below 50% Threshold)")
