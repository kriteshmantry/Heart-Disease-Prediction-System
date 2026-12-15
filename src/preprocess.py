"""Stage 4: cleaning (fixed rules) and preprocessing (learned from training data).

clean()              raw Kaggle/DB rows -> tidy numeric table with a binary `target`
build_preprocessor() sklearn ColumnTransformer: impute + scale + one-hot, fitted later on TRAIN only

Run from the project root to write data/processed/heart_clean.csv:
    python -m src.preprocess
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import IterativeImputer, MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROCESSED_CSV = Path(__file__).resolve().parent.parent / "data" / "processed" / "heart_clean.csv"

# Text -> the numeric codes the Streamlit form uses (classic UCI/Kaggle heart.csv convention).
CODES = {
    "sex": {"Male": 1, "Female": 0},
    "cp": {"typical angina": 0, "atypical angina": 1, "non-anginal": 2, "asymptomatic": 3},
    "fbs": {True: 1, False: 0},
    "exang": {True: 1, False: 0},
    "restecg": {"normal": 0, "st-t abnormality": 1, "lv hypertrophy": 2},
    "slope": {"upsloping": 0, "flat": 1, "downsloping": 2},
    "thal": {"normal": 1, "fixed defect": 2, "reversable defect": 3},
}

NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CATEGORICAL = ["cp", "restecg", "slope", "thal"]   # no natural order -> one-hot
BINARY = ["sex", "fbs", "exang"]                   # already 0/1 -> impute only
FEATURES = NUMERIC + CATEGORICAL + BINARY          # the 13 form fields; `dataset` deliberately excluded
TARGET = "target"


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Deterministic row-level cleaning. Nothing here is learned from the data, so it can't leak."""
    df = raw.copy()

    df[TARGET] = (df["num"] > 0).astype(int)            # stages 1-4 -> 1 (disease)
    df = df.drop(columns=["id", "num"])
    df = df.rename(columns={"thalch": "thalach"})

    # A cholesterol or blood pressure of 0 is impossible: it means "not measured".
    df.loc[df["chol"] == 0, "chol"] = np.nan
    df.loc[df["trestbps"] == 0, "trestbps"] = np.nan

    for col, mapping in CODES.items():
        before = df[col].notna()
        df[col] = df[col].map(mapping)
        unknown = before & df[col].isna()               # a value we have no code for
        if unknown.any():
            bad = sorted(raw.loc[unknown[unknown].index, col].astype(str).unique())
            raise ValueError(f"Unknown values in '{col}': {bad}")

    df[FEATURES] = df[FEATURES].astype(float)            # NaN-safe numeric dtype throughout
    # Exact repeats of the same patient add no information and would weight that patient double.
    return df.drop_duplicates().reset_index(drop=True)


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Model inputs (the 13 form fields) and the label. `dataset` stays in df for the cross-site test."""
    return df[FEATURES], df[TARGET]


def build_preprocessor(indicator_cols: tuple[str, ...] = (), impute: str = "median") -> ColumnTransformer:
    """Imputation, scaling and one-hot encoding. Must be fitted on the training split only.

    indicator_cols: columns that also get a 0/1 "was missing" flag (the ca/thal/slope experiment).
    Never pass chol or fbs: in this data their missingness mostly identifies the Swiss hospital.
    impute: "median" fills a missing number with the training median; "iterative" predicts it from
    the patient's other numbers (used by the SVM).
    """
    num_imputer = (IterativeImputer(random_state=42, max_iter=20) if impute == "iterative"
                   else SimpleImputer(strategy="median"))
    transformers = [
        ("num", Pipeline([("impute", num_imputer),
                          ("scale", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY),
    ]
    if indicator_cols:
        transformers.append(("missing", MissingIndicator(features="all"), list(indicator_cols)))
    return ColumnTransformer(transformers, sparse_threshold=0)


def prepare() -> pd.DataFrame:
    """Read raw rows from the database, clean them, and save a copy for inspection."""
    from src.load_data import read_raw

    df = clean(read_raw())
    PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_CSV, index=False)
    return df


if __name__ == "__main__":
    df = prepare()
    print(f"Cleaned: {len(df)} rows, {len(FEATURES)} features -> {PROCESSED_CSV.relative_to(Path.cwd())}")
    print("Missing % per feature (filled later by the pipeline):")
    print((df[FEATURES].isna().mean() * 100).round(1)[lambda s: s > 0].to_string())
