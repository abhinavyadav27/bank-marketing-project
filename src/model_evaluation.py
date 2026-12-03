"""Reproducible train/validation/test comparison for the six Sprint model families.

This script trains comparison-only models. It NEVER overwrites models/model.pkl.
It uses a stratified 60/20/20 split and writes reports/model_evaluation.csv.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preprocessing import prepare  # noqa: E402


def make_pipeline(num_feats, cat_feats, estimator):
    # Dense one-hot output supports GaussianNB as well as the other estimators.
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_feats),
        ("num", "passthrough", num_feats),
    ])
    return Pipeline([
        ("prepare", FunctionTransformer(prepare, validate=False)),
        ("pre", prep),
        ("model", estimator),
    ])


def main():
    with (ROOT / "params.yaml").open("r", encoding="utf-8") as f:
        params = yaml.safe_load(f) or {}

    evaluation = params.get("evaluation", {})
    seed = int(params.get("random_state", 42))
    test_size = float(evaluation.get("test_size", 0.20))
    validation_size = float(evaluation.get("validation_size", 0.20))
    if not (0 < test_size < 1 and 0 < validation_size < 1 and test_size + validation_size < 1):
        raise ValueError("evaluation.test_size and validation_size must be > 0 and sum to < 1")

    data_path = ROOT / evaluation.get("data_path", "data/bank.csv")
    config_path = ROOT / "models" / "config.json"
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")
    if not config_path.exists():
        raise FileNotFoundError(f"Feature configuration not found: {config_path}")

    df = pd.read_csv(data_path, sep=";")
    if "y" not in df.columns:
        raise ValueError("Dataset must contain target column 'y'.")
    df = df.dropna(subset=["y"]).copy()
    y = df.pop("y").astype(str).str.strip().str.lower()
    if not set(y.unique()).issubset({"yes", "no"}):
        raise ValueError("Target column 'y' must contain only yes/no values.")
    X = df

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    num_feats, cat_feats = cfg["num_feats"], cfg["cat_feats"]

    # Split once into train/validation/test: validation and test remain disjoint.
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=(validation_size + test_size), random_state=seed, stratify=y
    )
    relative_test = test_size / (validation_size + test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=relative_test, random_state=seed, stratify=y_temp
    )

    tuned = cfg.get("best_params", {})
    estimators = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        "Decision Tree": DecisionTreeClassifier(random_state=seed, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1),
        "SVM": LinearSVC(random_state=seed, class_weight="balanced", max_iter=5000),
        "Naive Bayes": GaussianNB(),
        "Random Forest (tuned)": RandomForestClassifier(random_state=seed, n_jobs=-1, **tuned),
    }

    rows = []
    for name, estimator in estimators.items():
        print(f"Training comparison model: {name}", flush=True)
        pipe = make_pipeline(num_feats, cat_feats, estimator)
        pipe.fit(X_train, y_train)
        rows.append({
            "model": name,
            "training_accuracy": accuracy_score(y_train, pipe.predict(X_train)),
            "validation_accuracy": accuracy_score(y_val, pipe.predict(X_val)),
            "test_accuracy": accuracy_score(y_test, pipe.predict(X_test)),
            "train_records": len(X_train),
            "validation_records": len(X_val),
            "test_records": len(X_test),
            "split": "stratified 60/20/20",
        })

    out = ROOT / "reports" / "model_evaluation.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows).sort_values("test_accuracy", ascending=False)
    result.to_csv(out, index=False, float_format="%.6f")
    print("Saved comparison-only split metrics:", out)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
