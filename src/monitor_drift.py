import os
import json
from datetime import datetime

import pandas as pd
from scipy.stats import ks_2samp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

REFERENCE_PATH = os.path.join(ROOT, "data", "bank.csv")
INFERENCE_LOG_PATH = os.path.join(ROOT, "logs", "predictions.csv")
REPORT_DIR = os.path.join(ROOT, "reports")

NUMERIC_FEATURES = [
    "age",
    "balance",
    "day",
    "duration",
    "campaign",
    "pdays",
    "previous"
]


def load_reference_data():
    """Load original Bank Marketing dataset."""

    if not os.path.exists(REFERENCE_PATH):
        raise FileNotFoundError("Bank dataset not found.")

    return pd.read_csv(REFERENCE_PATH, sep=";")


def load_inference_data():
    """Load customer inputs recorded during predictions."""

    if not os.path.exists(INFERENCE_LOG_PATH):
        return pd.DataFrame()

    return pd.read_csv(INFERENCE_LOG_PATH)


def detect_drift(reference, current, threshold=0.05):
    """Compare numerical features using the KS statistical test."""

    results = []

    for feature in NUMERIC_FEATURES:

        if feature not in reference.columns:
            continue

        if feature not in current.columns:
            continue

        reference_values = pd.to_numeric(
            reference[feature], errors="coerce"
        ).dropna()

        current_values = pd.to_numeric(
            current[feature], errors="coerce"
        ).dropna()

        if len(reference_values) == 0 or len(current_values) == 0:
            continue

        statistic, p_value = ks_2samp(
            reference_values,
            current_values
        )

        drift_detected = p_value < threshold

        results.append({
            "feature": feature,
            "ks_statistic": round(float(statistic), 4),
            "p_value": round(float(p_value), 6),
            "drift_detected": bool(drift_detected)
        })

    return pd.DataFrame(results)


def generate_report(results):

    os.makedirs(REPORT_DIR, exist_ok=True)

    report = {
        "timestamp": datetime.now().isoformat(),
        "project": "Bank Marketing Campaign Prediction",
        "total_features_checked": len(results),
        "drifted_features": int(
            results["drift_detected"].sum()
        ) if not results.empty else 0,
        "results": results.to_dict(orient="records")
    }

    report_path = os.path.join(
        REPORT_DIR,
        "drift_report.json"
    )

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    markdown_path = os.path.join(
        REPORT_DIR,
        "drift_report.md"
    )

    with open(markdown_path, "w") as file:
        file.write("# Bank Marketing Data Drift Report\n\n")
        file.write(f"Generated: {report['timestamp']}\n\n")
        file.write(
            f"Drifted features: {report['drifted_features']}\n\n"
        )

        if results.empty:
            file.write("No monitoring data available.\n")
        else:
            file.write(results.to_markdown(index=False))

    return report_path


def run_drift_monitoring():

    reference = load_reference_data()
    current = load_inference_data()

    if current.empty:
        raise ValueError(
            "No prediction records available. "
            "Make some predictions in the Streamlit app first."
        )

    results = detect_drift(reference, current)

    report_path = generate_report(results)

    return results, report_path