
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# LOAD MODEL FILES
# ==========================================

@st.cache_resource
def load_models():
    model = joblib.load("random_forest_model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    threshold = joblib.load("churn_threshold.pkl")

    return model, preprocessor, threshold


model, preprocessor, threshold = load_models()

# ==========================================
# HEADER
# ==========================================

st.title("📊 Telecom Customer Churn Prediction")

st.write(
    "Predict whether a telecom customer is likely to leave "
    "the company based on their account details and service usage."
)

st.divider()

# ==========================================
# CUSTOMER INPUTS
# ==========================================

st.subheader("Customer Information")

col1, col2 = st.columns(2)

with col1:
    state = st.selectbox(
        "State",
        options=[
            "AK", "AL", "AR", "AZ", "CA", "CO", "CT", "DC",
            "DE", "FL", "GA", "HI", "IA", "ID", "IL", "IN",
            "KS", "KY", "LA", "MA", "MD", "ME", "MI", "MN",
            "MO", "MS", "MT", "NC", "ND", "NE", "NH", "NJ",
            "NM", "NV", "NY", "OH", "OK", "OR", "PA", "RI",
            "SC", "SD", "TN", "TX", "UT", "VA", "VT", "WA",
            "WI", "WV", "WY"
        ]
    )

    account_length = st.number_input(
        "Account Length (Days)",
        min_value=1,
        max_value=500,
        value=100
    )

    international_plan = st.selectbox(
        "International Plan",
        ["No", "Yes"]
    )

    voice_mail_plan = st.selectbox(
        "Voice Mail Plan",
        ["No", "Yes"]
    )

    number_vmail_messages = st.number_input(
        "Number of Voice Mail Messages",
        min_value=0,
        max_value=100,
        value=0
    )

    customer_service_calls = st.number_input(
        "Customer Service Calls",
        min_value=0,
        max_value=20,
        value=1
    )

with col2:
    total_day_minutes = st.number_input(
        "Total Day Minutes",
        min_value=0.0,
        max_value=500.0,
        value=180.0
    )

    total_day_calls = st.number_input(
        "Total Day Calls",
        min_value=0,
        max_value=200,
        value=100
    )

    total_eve_minutes = st.number_input(
        "Total Evening Minutes",
        min_value=0.0,
        max_value=500.0,
        value=200.0
    )

    total_eve_calls = st.number_input(
        "Total Evening Calls",
        min_value=0,
        max_value=200,
        value=100
    )

    total_night_minutes = st.number_input(
        "Total Night Minutes",
        min_value=0.0,
        max_value=500.0,
        value=200.0
    )

    total_night_calls = st.number_input(
        "Total Night Calls",
        min_value=0,
        max_value=200,
        value=100
    )

    total_intl_minutes = st.number_input(
        "Total International Minutes",
        min_value=0.0,
        max_value=100.0,
        value=10.0
    )

    total_intl_calls = st.number_input(
        "Total International Calls",
        min_value=0,
        max_value=100,
        value=4
    )

st.divider()

# ==========================================
# PREDICTION
# ==========================================

if st.button("Predict Customer Churn", type="primary", use_container_width=True):

    customer_data = pd.DataFrame([{
        "State": state,
        "Account length": account_length,
        "International plan": international_plan,
        "Voice mail plan": voice_mail_plan,
        "Number vmail messages": number_vmail_messages,
        "Total day minutes": total_day_minutes,
        "Total day calls": total_day_calls,
        "Total eve minutes": total_eve_minutes,
        "Total eve calls": total_eve_calls,
        "Total night minutes": total_night_minutes,
        "Total night calls": total_night_calls,
        "Total intl minutes": total_intl_minutes,
        "Total intl calls": total_intl_calls,
        "Customer service calls": customer_service_calls
    }])

    # Apply saved preprocessing
    processed_data = preprocessor.transform(customer_data)

    # Predict probability
    churn_probability = model.predict_proba(processed_data)[0][1]

    # Apply selected threshold
    prediction = int(churn_probability >= threshold)

    st.divider()
    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Churn Probability",
            f"{churn_probability * 100:.2f}%"
        )

    with col2:
        st.metric(
            "Classification Threshold",
            f"{threshold:.2f}"
        )

    if prediction == 1:
        st.error(
            "⚠️ Churn Risk: This customer is predicted to churn."
        )

        st.warning(
            "Consider contacting this customer and reviewing "
            "their service experience or retention options."
        )

    else:
        st.success(
            "✅ Not Churn: This customer is predicted to stay."
        )

    st.caption(
        "This is a machine learning prediction, not a guarantee "
        "of future customer behavior."
    )
