import datetime
import json
import os
import sys

import joblib
import pandas as pd
import sklearn

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import preprocessing
import train

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(ROOT, "models", "model.pkl")
META_PATH = os.path.join(ROOT, "models", "meta.json")
LOG_PATH = os.path.join(ROOT, "logs", "predictions.csv")

_model = None


def _model_is_current():
    """Check whether the saved model matches the installed sklearn version."""

    try:
        with open(META_PATH, "r") as file:
            metadata = json.load(file)

        return metadata["sklearn"] == sklearn.__version__

    except Exception:
        return False


def load_model():
    """Load the trained model or retrain if necessary."""

    global _model

    if _model is None:

        if not (
            os.path.exists(MODEL_PATH)
            and _model_is_current()
        ):
            print("Training model for the current environment...")
            train.main()

        _model = joblib.load(MODEL_PATH)

    return _model


def log_prediction(record, probability, prediction):
    """Save customer details and prediction results."""

    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)

    row = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        **record,
        "probability": round(float(probability), 4),
        "prediction": prediction
    }

    new_data = pd.DataFrame([row])

    # Write the header if the file is missing or empty.
    write_header = (
        not os.path.exists(LOG_PATH)
        or os.path.getsize(LOG_PATH) == 0
    )

    new_data.to_csv(
        LOG_PATH,
        mode="a",
        header=write_header,
        index=False
    )


def predict(record, log=True):
    """
    Predict bank customer subscription.

    Returns:
        label: yes or no
        probability: probability of subscribing
    """

    df = pd.DataFrame([record])

    model = load_model()

    probabilities = model.predict_proba(df)[0]

    # Identify the probability belonging to class 1 (yes).
    yes_index = list(model.classes_).index(1)

    probability = float(probabilities[yes_index])

    label = "yes" if probability >= 0.5 else "no"

    if log:
        log_prediction(
            record,
            probability,
            label
        )

    return label, probability