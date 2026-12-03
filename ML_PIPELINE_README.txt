NEW FILE: src/ml_pipeline.py

Place ml_pipeline.py inside your existing project's src folder.
It orchestrates the two existing update scripts in sequence:
  1. src/model_building.py --params params.yaml
  2. src/model_evaluation.py

Run from the project root:
  python src/ml_pipeline.py

It does not overwrite models/model.pkl. It expects model_building.py,
model_evaluation.py, params.yaml, data/bank.csv, and models/config.json
to be present.
