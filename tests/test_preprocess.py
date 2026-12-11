import numpy as np
import pandas as pd
import pytest

from src.load_data import RAW_CSV
from src.preprocess import FEATURES, build_preprocessor, clean, split_xy


def raw_rows(**overrides):
    """Two valid raw rows in the Kaggle format; override columns to build edge cases."""
    base = {
        "id": [1, 2], "age": [63, 41], "sex": ["Male", "Female"], "dataset": ["Cleveland", "Hungary"],
        "cp": ["typical angina", "asymptomatic"], "trestbps": [145.0, 0.0], "chol": [233.0, 0.0],
        "fbs": [True, None], "restecg": ["lv hypertrophy", "normal"], "thalch": [150.0, 172.0],
        "exang": [False, True], "oldpeak": [2.3, -0.5], "slope": ["downsloping", None],
        "ca": [0.0, None], "thal": ["fixed defect", "reversable defect"], "num": [0, 3],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_target_is_binary_and_codes_match_the_app():
    df = clean(raw_rows())
    assert df["target"].tolist() == [0, 1]
    row = df.iloc[0]
    assert (row.sex, row.cp, row.fbs, row.restecg, row.exang, row.slope, row.thal) == (1, 0, 1, 2, 0, 2, 2)
    assert (df.iloc[1].sex, df.iloc[1].cp, df.iloc[1].thal) == (0, 3, 3)


def test_impossible_zeros_become_missing():
    df = clean(raw_rows())
    assert np.isnan(df.loc[1, "chol"]) and np.isnan(df.loc[1, "trestbps"])
    assert df.loc[0, "chol"] == 233


def test_real_missing_values_stay_missing_and_negative_oldpeak_kept():
    df = clean(raw_rows())
    assert np.isnan(df.loc[1, "fbs"]) and np.isnan(df.loc[1, "slope"]) and np.isnan(df.loc[1, "ca"])
    assert df.loc[1, "oldpeak"] == -0.5


def test_unknown_category_is_rejected():
    with pytest.raises(ValueError, match="cp"):
        clean(raw_rows(cp=["typical angina", "heartburn"]))


def test_duplicates_dropped_and_ids_ignored():
    raw = pd.concat([raw_rows(), raw_rows(id=[3, 4])], ignore_index=True)
    assert len(clean(raw)) == 2


def test_columns_and_split():
    X, y = split_xy(clean(raw_rows()))
    assert list(X.columns) == FEATURES and len(FEATURES) == 13
    assert "dataset" not in X and "target" not in X


def test_preprocessor_fills_scales_and_encodes():
    X, _ = split_xy(clean(pd.concat([raw_rows(), raw_rows(id=[3, 4], age=[50, 70])], ignore_index=True)))
    pre = build_preprocessor().fit(X)
    out = pre.transform(X)
    assert not np.isnan(out).any()                                     # every gap filled
    names = list(pre.get_feature_names_out())
    age = out[:, names.index("num__age")]
    assert abs(age.mean()) < 1e-9 and abs(age.std() - 1) < 1e-9        # standardized
    assert "cat__cp_3.0" in names and "cat__cp_0.0" in names           # one-hot columns


def test_preprocessor_handles_unseen_category_at_predict_time():
    X, _ = split_xy(clean(raw_rows()))
    pre = build_preprocessor().fit(X)
    new = X.iloc[[0]].copy()
    new["cp"] = 2.0                                                    # code not seen in training
    assert not np.isnan(pre.transform(new)).any()


def test_missing_indicator_option_adds_flags():
    X, _ = split_xy(clean(raw_rows()))
    names = list(build_preprocessor(indicator_cols=("ca", "slope")).fit(X).get_feature_names_out())
    assert "missing__missingindicator_ca" in names and "missing__missingindicator_slope" in names


@pytest.mark.skipif(not RAW_CSV.exists(), reason="raw CSV not downloaded")
def test_real_dataset_cleans_as_expected():
    df = clean(pd.read_csv(RAW_CSV))
    assert len(df) == 918                                             # 920 minus 2 duplicates
    assert df["target"].sum() == 508                                  # one duplicate was a disease case
    assert df["chol"].isna().sum() == 201                             # 172 zeros + 30 blanks, minus 1 duplicate
    pre = build_preprocessor().fit(split_xy(df)[0])
    assert not np.isnan(pre.transform(split_xy(df)[0])).any()
