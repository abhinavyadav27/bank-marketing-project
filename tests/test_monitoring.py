import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")

sys.path.insert(0, SRC)

from monitor_drift import (
    detect_drift,
    generate_report
)


def create_sample_data():

    reference = pd.DataFrame({
        "age": [25, 30, 35, 40, 45, 50, 55, 60],
        "balance": [100, 200, 300, 400, 500, 600, 700, 800],
        "day": [1, 2, 3, 4, 5, 6, 7, 8],
        "duration": [100, 120, 140, 160, 180, 200, 220, 240],
        "campaign": [1, 1, 2, 2, 3, 3, 4, 4],
        "pdays": [-1, -1, 10, 20, 30, 40, 50, 60],
        "previous": [0, 0, 1, 1, 2, 2, 3, 3]
    })

    current = reference.copy()

    return reference, current


def test_monitoring_import():

    assert callable(detect_drift)
    assert callable(generate_report)


def test_no_drift_in_identical_data():

    reference, current = create_sample_data()

    results = detect_drift(reference, current)

    assert not results.empty
    assert results["drift_detected"].sum() == 0


def test_drift_detection():

    reference, current = create_sample_data()

    current["balance"] = [
        10000, 12000, 14000, 16000,
        18000, 20000, 22000, 24000
    ]

    results = detect_drift(reference, current)

    balance_result = results[
        results["feature"] == "balance"
    ]

    assert not balance_result.empty
    assert bool(
        balance_result.iloc[0]["drift_detected"]
    )


def test_report_generation():

    reference, current = create_sample_data()

    results = detect_drift(reference, current)

    report_path = generate_report(results)

    assert os.path.exists(report_path)
    assert report_path.endswith("drift_report.json")


def test_report_contains_results():

    reference, current = create_sample_data()

    results = detect_drift(reference, current)

    report_path = generate_report(results)

    assert os.path.getsize(report_path) > 0