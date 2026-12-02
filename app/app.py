import os
import sys

import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")

sys.path.insert(0, SRC)

from predict import load_model, predict
from monitor_drift import run_drift_monitoring

st.set_page_config(
    page_title="Bank Term Deposit Prediction",
    page_icon="🏦",
    layout="wide"
)

st.title("🏦 Bank Marketing Campaign Prediction")
st.write(
    "Predict whether a customer is likely to subscribe "
    "to a bank term deposit."
)


@st.cache_resource
def get_model():
    return load_model()


# Load model
try:
    get_model()
    st.success("Prediction model loaded successfully.")
except Exception as e:
    st.error(f"Model loading failed: {e}")
    st.stop()


prediction_tab, monitoring_tab = st.tabs([
    "Customer Prediction",
    "Data Drift Monitoring"
])


# ==========================================
# TAB 1: CUSTOMER PREDICTION
# ==========================================

with prediction_tab:

    st.header("Customer Details")

    c1, c2 = st.columns(2)

    with c1:

        st.subheader("Personal Information")

        age = st.number_input("Age", 18, 100, 40)

        job = st.selectbox(
            "Job",
            [
                "admin.", "blue-collar", "entrepreneur",
                "housemaid", "management", "retired",
                "self-employed", "services", "student",
                "technician", "unemployed", "unknown"
            ]
        )

        marital = st.selectbox(
            "Marital Status",
            ["married", "single", "divorced"]
        )

        education = st.selectbox(
            "Education",
            ["primary", "secondary", "tertiary", "unknown"]
        )

        default = st.selectbox(
            "Credit in Default?",
            ["no", "yes"]
        )

        balance = st.number_input(
            "Average Yearly Balance",
            -10000, 120000, 1000
        )

        housing = st.selectbox(
            "Housing Loan?",
            ["yes", "no"]
        )

        loan = st.selectbox(
            "Personal Loan?",
            ["no", "yes"]
        )

    with c2:

        st.subheader("Campaign Information")

        contact = st.selectbox(
            "Contact Type",
            ["cellular", "telephone", "unknown"]
        )

        day = st.number_input(
            "Last Contact Day",
            1, 31, 15
        )

        month = st.selectbox(
            "Last Contact Month",
            [
                "jan", "feb", "mar", "apr", "may", "jun",
                "jul", "aug", "sep", "oct", "nov", "dec"
            ],
            index=4
        )

        duration = st.number_input(
            "Last Call Duration (seconds)",
            0, 5000, 200
        )

        campaign = st.number_input(
            "Contacts During This Campaign",
            1, 70, 2
        )

        pdays = st.number_input(
            "Days Since Previous Contact (-1 = Never)",
            -1, 900, -1
        )

        previous = st.number_input(
            "Previous Contacts",
            0, 300, 0
        )

        poutcome = st.selectbox(
            "Previous Campaign Outcome",
            ["unknown", "failure", "other", "success"]
        )

    if st.button("Predict Subscription", type="primary"):

        record = {
            "age": age,
            "job": job,
            "marital": marital,
            "education": education,
            "default": default,
            "balance": balance,
            "housing": housing,
            "loan": loan,
            "contact": contact,
            "day": day,
            "month": month,
            "duration": duration,
            "campaign": campaign,
            "pdays": pdays,
            "previous": previous,
            "poutcome": poutcome
        }

        try:

            label, probability = predict(record)

            st.subheader("Prediction Result")

            if label == "yes":
                st.success(
                    f"Customer is likely to subscribe. "
                    f"Probability: {probability:.1%}"
                )
            else:
                st.error(
                    f"Customer is unlikely to subscribe. "
                    f"Probability: {probability:.1%}"
                )

            st.progress(float(probability))

            st.metric(
                "Subscription Probability",
                f"{probability:.2%}"
            )

            st.info(
                "This prediction has been recorded "
                "for monitoring."
            )

        except Exception as e:
            st.error(f"Prediction failed: {e}")

    log_path = os.path.join(ROOT, "logs", "predictions.csv")

    if os.path.exists(log_path):

        with st.expander("Recent Prediction History"):

            history = pd.read_csv(log_path)

            st.dataframe(
                history.tail(10),
                use_container_width=True
            )


# ==========================================
# TAB 2: DATA DRIFT MONITORING
# ==========================================

with monitoring_tab:

    st.header("Data Drift Monitoring")

    st.write(
        "Compare customer data recorded during predictions "
        "with the original Bank Marketing dataset."
    )

    if st.button("Run Data Drift Check", type="primary"):

        try:

            with st.spinner("Checking customer data for drift..."):

                results, report_path = run_drift_monitoring()

            st.success("Drift monitoring completed!")

            if results.empty:

                st.warning("No numerical features were available.")

            else:

                drift_count = int(
                    results["drift_detected"].sum()
                )

                st.metric(
                    "Features Checked",
                    len(results)
                )

                st.metric(
                    "Features With Drift",
                    drift_count
                )

                st.subheader("Drift Detection Results")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                if drift_count > 0:
                    st.warning(
                        "Data drift detected in one or more features."
                    )
                else:
                    st.success(
                        "No statistically significant drift detected."
                    )

                st.download_button(
                    "Download Drift Report",
                    data=open(report_path, "rb").read(),
                    file_name="drift_report.json",
                    mime="application/json"
                )

        except ValueError as e:

            st.warning(str(e))

        except Exception as e:

            st.error(f"Monitoring failed: {e}")

    log_path = os.path.join(ROOT, "logs", "predictions.csv")

    if os.path.exists(log_path):

        st.subheader("Monitoring Data")

        logs = pd.read_csv(log_path)

        st.write(
            f"Total recorded predictions: {len(logs)}"
        )

        st.dataframe(
            logs.tail(10),
            use_container_width=True
        )