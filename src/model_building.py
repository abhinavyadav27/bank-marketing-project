"""Create model comparison reports from the project's completed Sprint experiments.

This script intentionally does not retrain models or overwrite models/model.pkl.
It validates the existing experiment results and publishes consistent reports
for the Streamlit Model Comparison tab and DVC pipeline.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PARAMS = ROOT / "params.yaml"
EXPERIMENTS_PATH = ROOT / "models" / "experiments.csv"

REQUIRED_COLUMNS = ["model", "accuracy", "precision", "recall", "f1"]
OPTIONAL_METRICS = ["roc_auc"]


def load_parameters(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def run_model_building(params_path: Path = DEFAULT_PARAMS) -> pd.DataFrame:
    """Validate Sprint metrics and generate CSV, Markdown, and selection JSON."""
    params = load_parameters(params_path)
    source = ROOT / params.get("experiments", {}).get("path", "models/experiments.csv")
    metric = str(params.get("selection", {}).get("metric", "f1")).lower()

    if not source.exists():
        raise FileNotFoundError(f"Experiment results not found: {source}")
    if metric not in {"accuracy", "precision", "recall", "f1", "roc_auc"}:
        raise ValueError("selection.metric must be accuracy, precision, recall, f1, or roc_auc")

    results = pd.read_csv(source)
    missing = [column for column in REQUIRED_COLUMNS if column not in results.columns]
    if missing:
        raise ValueError("Experiment CSV is missing required columns: " + ", ".join(missing))
    if metric not in results.columns:
        if metric == "roc_auc":
            raise ValueError("ROC-AUC is not recorded in models/experiments.csv; choose f1 or another available metric in params.yaml")
        raise ValueError(f"Selection metric '{metric}' is not available in the experiment file")

    for column in ["accuracy", "precision", "recall", "f1", *OPTIONAL_METRICS]:
        if column in results.columns:
            results[column] = pd.to_numeric(results[column], errors="coerce")
    results = results.dropna(subset=["model", metric]).copy()
    if results.empty:
        raise ValueError("No valid model experiment rows were found.")
    for column in ["accuracy", "precision", "recall", "f1", *OPTIONAL_METRICS]:
        if column in results.columns and ((results[column] < 0) | (results[column] > 1)).any():
            raise ValueError(f"Metric '{column}' must contain values between 0 and 1.")

    results = results.sort_values(metric, ascending=False).reset_index(drop=True)
    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    csv_path = reports_dir / "model_comparison.csv"
    md_path = reports_dir / "model_comparison.md"
    selection_path = reports_dir / "model_selection.json"
    results.to_csv(csv_path, index=False, float_format="%.6f")

    display_columns = [c for c in ["model", "accuracy", "precision", "recall", "f1", "roc_auc", "stage"] if c in results.columns]
    markdown_table = results[display_columns].to_markdown(index=False, floatfmt=".4f")
    md_path.write_text(
        "# Bank Marketing Model Comparison\n\n"
        f"Source: `{source.relative_to(ROOT).as_posix()}`  \n"
        f"Selection metric: `{metric}`\n\n"
        + markdown_table
        + "\n\nThese results are the recorded Sprint experiment metrics. "
        "This report-generation step does not retrain models or change the deployed model.\n",
        encoding="utf-8",
    )

    champion = results.iloc[0]
    selection = {
        "selected_model": str(champion["model"]),
        "selection_metric": metric,
        "selection_value": round(float(champion[metric]), 6),
        "source_file": source.relative_to(ROOT).as_posix(),
        "models_compared": int(len(results)),
        "note": "Selected from the recorded Sprint experiment metrics; no model was retrained or replaced.",
    }
    selection_path.write_text(json.dumps(selection, indent=2), encoding="utf-8")

    print(f"Compared {len(results)} recorded model experiments using {metric}.")
    print(results[display_columns].to_string(index=False))
    print(f"Created {csv_path.relative_to(ROOT)}")
    print(f"Created {md_path.relative_to(ROOT)}")
    print(f"Created {selection_path.relative_to(ROOT)}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Bank Marketing model comparison reports.")
    parser.add_argument("--params", default=str(DEFAULT_PARAMS), help="Path to params.yaml")
    args = parser.parse_args()
    run_model_building(Path(args.params))


if __name__ == "__main__":
    main()
