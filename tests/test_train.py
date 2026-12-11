import numpy as np
import pandas as pd
import pytest

from src.load_data import RAW_CSV
from src.preprocess import clean
from src.train import best_without_flags, candidates, get_split, has_flags

pytestmark = pytest.mark.skipif(not RAW_CSV.exists(), reason="raw CSV not downloaded")


@pytest.fixture(scope="module")
def df():
    return clean(pd.read_csv(RAW_CSV))


def test_split_is_80_20_stratified_and_repeatable(df):
    X_tr, X_te, y_tr, y_te = get_split(df)
    assert len(X_tr) + len(X_te) == len(df) and len(X_te) == round(0.2 * len(df))
    assert abs(y_tr.mean() - y_te.mean()) < 0.01                      # same disease rate in both parts
    assert set(X_tr.index).isdisjoint(X_te.index)                      # no patient in both
    assert list(get_split(df)[1].index) == list(X_te.index)            # same split every run


def test_every_candidate_trains_and_outputs_probabilities(df):
    X_tr, X_te, y_tr, _ = get_split(df)
    for name, (pipe, grid) in candidates().items():
        pipe.fit(X_tr, y_tr)
        p = pipe.predict_proba(X_te)[:, 1]
        assert ((p >= 0) & (p <= 1)).all() and not np.isnan(p).any(), name
        assert sum(has_flags(prep) for prep in grid["prep"]) == 1, name  # grid tries flags on and off


def test_refit_rule_never_picks_a_flagged_config():
    pipe, grid = candidates()["logistic_regression"]
    no_flags, flags = grid["prep"] if not has_flags(grid["prep"][0]) else grid["prep"][::-1]
    results = {"param_prep": [flags, no_flags, no_flags], "mean_test_f2": np.array([0.99, 0.80, 0.85])}
    assert best_without_flags(results) == 2                            # 0.99 has flags, so it's skipped
