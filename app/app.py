import os, sys

import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from predict import load_model, predict

st.set_page_config(page_title="Bank Term Deposit Prediction", page_icon="🏦")
st.title("🏦 Term Deposit Subscription Prediction")
st.write("Enter the client and campaign details to predict whether the client will subscribe.")


@st.cache_resource(show_spinner="Loading the model (the very first run on a new computer trains it, about a minute)...")
def get_model():
    return load_model()


get_model()

c1, c2 = st.columns(2)
with c1:
    st.subheader("Client details")
    age = st.number_input("Age", 18, 100, 40)
    job = st.selectbox("Job", ["admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired",
                               "self-employed", "services", "student", "technician", "unemployed", "unknown"])
    marital = st.selectbox("Marital status", ["married", "single", "divorced"])
    education = st.selectbox("Education", ["primary", "secondary", "tertiary", "unknown"])
    default = st.selectbox("Credit in default?", ["no", "yes"])
    balance = st.number_input("Average yearly balance (euros)", -10000, 120000, 1000)
    housing = st.selectbox("Housing loan?", ["yes", "no"])
    loan = st.selectbox("Personal loan?", ["no", "yes"])
with c2:
    st.subheader("Campaign details")
    contact = st.selectbox("Contact type", ["cellular", "telephone", "unknown"])
    day = st.number_input("Last contact day of month", 1, 31, 15)
    month = st.selectbox("Last contact month", ["jan", "feb", "mar", "apr", "may", "jun",
                                                "jul", "aug", "sep", "oct", "nov", "dec"], index=4)
    duration = st.number_input("Last call duration (seconds)", 0, 5000, 200)
    campaign = st.number_input("Contacts in this campaign", 1, 70, 2)
    pdays = st.number_input("Days since last contact (-1 = never)", -1, 900, -1)
    previous = st.number_input("Contacts before this campaign", 0, 300, 0)
    poutcome = st.selectbox("Previous campaign outcome", ["unknown", "failure", "other", "success"])

if st.button("Predict"):
    record = dict(age=age, job=job, marital=marital, education=education, default=default, balance=balance,
                  housing=housing, loan=loan, contact=contact, day=day, month=month, duration=duration,
                  campaign=campaign, pdays=pdays, previous=previous, poutcome=poutcome)
    label, proba = predict(record)
    st.subheader("Result")
    if label == "yes":
        st.success(f"✅ Likely to SUBSCRIBE to a term deposit (probability {proba:.1%})")
    else:
        st.error(f"❌ Unlikely to subscribe (probability of subscribing {proba:.1%})")
    st.progress(min(max(proba, 0.0), 1.0))

log_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs", "predictions.csv")
if os.path.exists(log_path):
    with st.expander("Recent predictions (log)"):
        st.dataframe(pd.read_csv(log_path).tail(10))
