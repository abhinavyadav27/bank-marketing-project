import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(ROOT, "data", "bank.csv")

EXPECTED_COLUMNS = [
    "age", "job", "marital", "education",
    "default", "balance", "housing", "loan",
    "contact", "day", "month", "duration",
    "campaign", "pdays", "previous", "poutcome", "y"
]


def test_dataset_exists():
    assert os.path.exists(DATA_PATH)


def test_dataset_shape_and_columns():
    df = pd.read_csv(DATA_PATH, sep=";")

    assert len(df) == 45211
    assert list(df.columns) == EXPECTED_COLUMNS


def test_target_values():
    df = pd.read_csv(DATA_PATH, sep=";")

    assert set(df["y"].unique()) == {"yes", "no"}


def test_dataset_has_no_missing_values():
    df = pd.read_csv(DATA_PATH, sep=";")

    assert df.isnull().sum().sum() == 0