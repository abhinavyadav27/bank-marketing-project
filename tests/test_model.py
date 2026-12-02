import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")

sys.path.insert(0, SRC)

from predict import load_model, predict


SAMPLE_CUSTOMER = {
    "age": 40,
    "job": "admin.",
    "marital": "married",
    "education": "secondary",
    "default": "no",
    "balance": 1000,
    "housing": "yes",
    "loan": "no",
    "contact": "cellular",
    "day": 15,
    "month": "may",
    "duration": 200,
    "campaign": 2,
    "pdays": -1,
    "previous": 0,
    "poutcome": "unknown"
}


def test_model_exists_and_loads():
    model = load_model()
    assert model is not None


def test_model_is_pipeline():
    model = load_model()
    assert hasattr(model, "predict")
    assert hasattr(model, "predict_proba")


def test_prediction_output():
    label, probability = predict(
        SAMPLE_CUSTOMER,
        log=False
    )

    assert label in ["yes", "no"]
    assert 0 <= probability <= 1


def test_prediction_probability():
    model = load_model()

    df = pd.DataFrame([SAMPLE_CUSTOMER])

    probabilities = model.predict_proba(df)

    assert probabilities.shape == (1, 2)
    assert abs(probabilities.sum() - 1.0) < 0.0001


def test_prediction_is_consistent():
    first = predict(SAMPLE_CUSTOMER, log=False)
    second = predict(SAMPLE_CUSTOMER, log=False)

    assert first[0] == second[0]
    assert abs(first[1] - second[1]) < 0.000001