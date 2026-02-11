import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- Page Config ---
st.set_page_config(page_title="Churn Predictor", page_icon="📡", layout="wide")
st.title("📡 Telco Customer Churn Predictor")
st.markdown("Predict whether a customer is likely to churn based on their profile and service usage.")

# --- Load Model ---
@st.cache_resource
def load_model():
    model = joblib.load("models/xgb_churn_model.joblib")
    scaler = joblib.load("models/scaler.joblib")
    feature_names = joblib.load("models/feature_names.joblib")
    return model, scaler, feature_names

model, scaler, feature_names = load_model()

# --- Sidebar Inputs ---
st.sidebar.header("Customer Profile")

gender = st.sidebar.selectbox("Gender", ["Male", "Female"])
senior = st.sidebar.selectbox("Senior Citizen", ["No", "Yes"])
partner = st.sidebar.selectbox("Partner", ["No", "Yes"])
dependents = st.sidebar.selectbox("Dependents", ["No", "Yes"])

st.sidebar.header("Account Info")
tenure = st.sidebar.slider("Tenure (months)", 0, 72, 12)
contract = st.sidebar.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperless = st.sidebar.selectbox("Paperless Billing", ["No", "Yes"])
payment = st.sidebar.selectbox("Payment Method", [
    "Electronic check", "Mailed check", 
    "Bank transfer (automatic)", "Credit card (automatic)"
])
monthly = st.sidebar.slider("Monthly Charges ($)", 18.0, 120.0, 70.0, step=0.5)
total = st.sidebar.number_input("Total Charges ($)", 0.0, 9000.0, float(tenure * monthly), step=10.0)

st.sidebar.header("Services")
phone = st.sidebar.selectbox("Phone Service", ["No", "Yes"])
multiple = st.sidebar.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
internet = st.sidebar.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
security = st.sidebar.selectbox("Online Security", ["No", "Yes", "No internet service"])
backup = st.sidebar.selectbox("Online Backup", ["No", "Yes", "No internet service"])
protection = st.sidebar.selectbox("Device Protection", ["No", "Yes", "No internet service"])
tech = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])
tv = st.sidebar.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
movies = st.sidebar.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

# --- Build Feature Vector ---
def build_features():
    data = {
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "tenure": tenure,
        "MonthlyCharges": monthly,
        "TotalCharges": total,
        "gender_Male": 1 if gender == "Male" else 0,
        "Partner_Yes": 1 if partner == "Yes" else 0,
        "Dependents_Yes": 1 if dependents == "Yes" else 0,
        "PhoneService_Yes": 1 if phone == "Yes" else 0,
        "MultipleLines_No phone service": 1 if multiple == "No phone service" else 0,
        "MultipleLines_Yes": 1 if multiple == "Yes" else 0,
        "InternetService_Fiber optic": 1 if internet == "Fiber optic" else 0,
        "InternetService_No": 1 if internet == "No" else 0,
        "OnlineSecurity_No internet service": 1 if security == "No internet service" else 0,
        "OnlineSecurity_Yes": 1 if security == "Yes" else 0,
        "OnlineBackup_No internet service": 1 if backup == "No internet service" else 0,
        "OnlineBackup_Yes": 1 if backup == "Yes" else 0,
        "DeviceProtection_No internet service": 1 if protection == "No internet service" else 0,
        "DeviceProtection_Yes": 1 if protection == "Yes" else 0,
        "TechSupport_No internet service": 1 if tech == "No internet service" else 0,
        "TechSupport_Yes": 1 if tech == "Yes" else 0,
        "StreamingTV_No internet service": 1 if tv == "No internet service" else 0,
        "StreamingTV_Yes": 1 if tv == "Yes" else 0,
        "StreamingMovies_No internet service": 1 if movies == "No internet service" else 0,
        "StreamingMovies_Yes": 1 if movies == "Yes" else 0,
        "Contract_One year": 1 if contract == "One year" else 0,
        "Contract_Two year": 1 if contract == "Two year" else 0,
        "PaperlessBilling_Yes": 1 if paperless == "Yes" else 0,
        "PaymentMethod_Credit card (automatic)": 1 if payment == "Credit card (automatic)" else 0,
        "PaymentMethod_Electronic check": 1 if payment == "Electronic check" else 0,
        "PaymentMethod_Mailed check": 1 if payment == "Mailed check" else 0,
    }
    
    df = pd.DataFrame([data])
    num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    df[num_cols] = scaler.transform(df[num_cols])
    return df[feature_names]

# --- Prediction ---
X_input = build_features()
prob = model.predict_proba(X_input)[0]
churn_prob = prob[1]
retain_prob = prob[0]

# --- Display Results ---
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Churn Probability", f"{churn_prob:.1%}")
with col2:
    st.metric("Retention Probability", f"{retain_prob:.1%}")
with col3:
    risk = "🔴 High Risk" if churn_prob > 0.6 else "🟡 Medium Risk" if churn_prob > 0.3 else "🟢 Low Risk"
    st.metric("Risk Level", risk)

# Progress bar
st.subheader("Churn Risk Score")
st.progress(float(min(churn_prob, 1.0)))

# Risk-based recommendations
st.subheader("Recommended Actions")
if churn_prob > 0.6:
    st.error("⚠️ This customer is at high risk of churning. Consider:")
    actions = []
    if contract == "Month-to-month":
        actions.append("• Offer a discounted annual or two-year contract")
    if payment == "Electronic check":
        actions.append("• Encourage switching to automatic payment (bank transfer or credit card)")
    if internet == "Fiber optic" and security == "No":
        actions.append("• Bundle online security with their fiber optic plan")
    if tech == "No":
        actions.append("• Offer a free trial of tech support")
    if tenure < 12:
        actions.append("• Assign a dedicated account manager for the first year")
    if not actions:
        actions.append("• Schedule a proactive retention call")
    for a in actions:
        st.write(a)
elif churn_prob > 0.3:
    st.warning("⚡ Moderate churn risk. Monitor this customer and consider loyalty rewards.")
else:
    st.success("✅ Low churn risk. This customer appears satisfied with their services.")

# --- Footer ---
st.markdown("---")
st.markdown("**Model:** Tuned XGBoost | **Dataset:** IBM Telco Customer Churn | **AUC:** 0.811")