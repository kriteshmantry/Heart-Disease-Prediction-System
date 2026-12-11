"""Load the raw Kaggle CSV into the `patients_raw` table.

Run from the project root:  python -m src.load_data
"""
from pathlib import Path

import pandas as pd

from src.db import engine

RAW_CSV = Path(__file__).resolve().parent.parent / "data" / "raw" / "heart_disease_uci.csv"
TABLE = "patients_raw"
EXPECTED_COLUMNS = [
    "id", "age", "sex", "dataset", "cp", "trestbps", "chol", "fbs",
    "restecg", "thalch", "exang", "oldpeak", "slope", "ca", "thal", "num",
]


def load() -> int:
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"{RAW_CSV} not found. Download it from Kaggle (see README).")

    df = pd.read_csv(RAW_CSV)
    if list(df.columns) != EXPECTED_COLUMNS:
        raise ValueError(f"Unexpected columns: {list(df.columns)}")

    # Raw copy, unchanged; cleaning happens in preprocess.py. Replace keeps reruns idempotent.
    df.to_sql(TABLE, engine, if_exists="replace", index=False)
    return len(df)


def read_raw() -> pd.DataFrame:
    """What training uses: the raw data, read back from the database."""
    # ORDER BY: Postgres returns rows in arbitrary order otherwise, which would make splits non-reproducible.
    return pd.read_sql(f"SELECT * FROM {TABLE} ORDER BY id", engine)


if __name__ == "__main__":
    n = load()
    print(f"Loaded {n} rows into '{TABLE}' ({engine.dialect.name}).")
