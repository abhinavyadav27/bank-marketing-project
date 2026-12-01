import datetime, json, os, sys

import joblib
import pandas as pd
import sklearn

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import preprocessing  # noqa: F401  (the saved pipeline needs this module to be importable)
import train

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "model.pkl")
META_PATH = os.path.join(ROOT, "models", "meta.json")
LOG_PATH = os.path.join(ROOT, "logs", "predictions.csv")
_model = None


def _model_is_current():
    """The saved model is only reused if it was created with this scikit-learn version."""
    try:
        return json.load(open(META_PATH))["sklearn"] == sklearn.__version__
    except Exception:
        return False


def load_model():
    global _model
    if _model is None:
        if not (os.path.exists(MODEL_PATH) and _model_is_current()):
            train.main()                      # different computer or version: trains and saves the model
        _model = joblib.load(MODEL_PATH)
    return _model


def predict(record, log=True):
    """record: dict with the 16 raw input columns. Returns (label, probability_of_yes)."""
    df = pd.DataFrame([record])
    proba = float(load_model().predict_proba(df)[0, 1])
    label = "yes" if proba >= 0.5 else "no"
    if log:
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        row = {"timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
               **record, "probability": round(proba, 4), "prediction": label}
        pd.DataFrame([row]).to_csv(LOG_PATH, mode="a", header=not os.path.exists(LOG_PATH), index=False)
    return label, proba
