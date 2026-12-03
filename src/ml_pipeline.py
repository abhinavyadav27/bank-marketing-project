"""Run the Bank Marketing model-report and evaluation stages in sequence.

Run from any working directory with:
    python src/ml_pipeline.py

This orchestrator calls the existing project scripts. It does not replace
models/model.pkl or alter the existing prediction pipeline.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable


def run_stage(title: str, script: str, *args: str) -> None:
    script_path = ROOT / "src" / script
    if not script_path.is_file():
        raise FileNotFoundError(
            f"Required pipeline stage is missing: {script_path}\n"
            "Check that the project update files were copied into the correct folders."
        )

    command = [PYTHON, str(script_path), *args]
    print(f"\n{'=' * 68}\n{title}\n{'=' * 68}", flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main() -> int:
    print("Bank Marketing ML pipeline", flush=True)
    print(f"Project root: {ROOT}", flush=True)

    # Stage 1: Build the comparison report from recorded Sprint experiments.
    run_stage(
        "STAGE 1/2 — Generate Sprint model comparison reports",
        "model_building.py",
        "--params",
        str(ROOT / "params.yaml"),
    )

    # Stage 2: Train comparison-only models on a reproducible stratified split.
    # This writes reports/model_evaluation.csv and does not overwrite model.pkl.
    run_stage(
        "STAGE 2/2 — Calculate train / validation / test accuracy",
        "model_evaluation.py",
    )

    expected = ROOT / "reports" / "model_evaluation.csv"
    if not expected.is_file():
        raise FileNotFoundError(
            f"Pipeline finished without creating the expected report: {expected}"
        )

    print("\nPIPELINE COMPLETED SUCCESSFULLY", flush=True)
    print(f"Evaluation report: {expected}", flush=True)
    print("The deployed models/model.pkl was not replaced.", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except subprocess.CalledProcessError as exc:
        print(
            f"\nPIPELINE STOPPED: stage command failed with exit code {exc.returncode}.",
            file=sys.stderr,
        )
        raise SystemExit(exc.returncode)
    except Exception as exc:
        print(f"\nPIPELINE ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
