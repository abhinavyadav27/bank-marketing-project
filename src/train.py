import json, os, sys

import joblib
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocessing import build_pipeline

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(ROOT, "models", "model.pkl")
META_PATH = os.path.join(ROOT, "models", "meta.json")


def main(csv_path=os.path.join(ROOT, "data", "bank.csv")):
    cfg = json.load(open(os.path.join(ROOT, "models", "config.json")))
    df = pd.read_csv(csv_path, sep=";")
    df["y"] = df["y"].map({"no": 0, "yes": 1})
    X, y = df.drop(columns="y"), df["y"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    model = RandomForestClassifier(random_state=42, n_jobs=-1, **cfg["best_params"])
    pipe = build_pipeline(cfg["num_feats"], cfg["cat_feats"], model).fit(X_tr, y_tr)

    pred = pipe.predict(X_te)
    metrics = {"accuracy": accuracy_score(y_te, pred), "precision": precision_score(y_te, pred),
               "recall": recall_score(y_te, pred), "f1": f1_score(y_te, pred)}
    joblib.dump(pipe, MODEL_PATH, compress=3)
    json.dump({"sklearn": sklearn.__version__, "test_metrics": {k: round(v, 4) for k, v in metrics.items()}},
              open(META_PATH, "w"), indent=2)
    print("Saved models/model.pkl | test metrics:", {k: round(v, 3) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
