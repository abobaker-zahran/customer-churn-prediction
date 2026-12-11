import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉")

THRESHOLD = 0.35


@st.cache_resource
def load():
    return joblib.load("model/churn_model.joblib"), joblib.load("model/meta.joblib")


model, meta = load()
opts = meta["cat_options"]
rng = meta["num_ranges"]

st.title("Customer Churn Predictor")
st.write("Estimate how likely a telecom customer is to leave, based on the IBM Telco dataset.")

row = {}
left, right = st.columns(2)
for i, col in enumerate(opts):
    with (left if i % 2 == 0 else right):
        row[col] = st.selectbox(col, opts[col], key=col)

senior = st.selectbox("SeniorCitizen", ["No", "Yes"])
row["SeniorCitizen"] = 1 if senior == "Yes" else 0
row["tenure"] = st.slider("Tenure (months)", int(rng["tenure"][0]), int(rng["tenure"][1]), 12)
row["MonthlyCharges"] = st.number_input(
    "Monthly charges", float(rng["MonthlyCharges"][0]), float(rng["MonthlyCharges"][1]), 70.0
)
row["TotalCharges"] = row["tenure"] * row["MonthlyCharges"]
st.caption("Total charges are estimated as tenure x monthly charges.")

if st.button("Predict"):
    X_new = pd.DataFrame([row])[meta["columns"]]
    p = float(model.predict_proba(X_new)[0, 1])
    st.metric("Churn risk score", f"{p:.0%}")
    if p >= THRESHOLD:
        st.error("High risk: consider a retention offer.")
    else:
        st.success("Lower risk.")

st.caption(
    "Random Forest, test ROC-AUC 0.84. The score comes from a model trained with balanced "
    "class weights, so treat it as a risk score, not an exact probability."
)