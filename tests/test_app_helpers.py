from pathlib import Path

import joblib
import pandas as pd
import pytest
from sqlalchemy import create_engine, text

from src.db import log_prediction
from src.explain import LABELS, explain, field_of, make_explainer
from src.preprocess import FEATURES
from src.suggestions import risk_band, suggestions

MODEL = Path(__file__).resolve().parent.parent / "models" / "model.joblib"
HEALTHY = dict(age=50, sex=0, cp=0, trestbps=120, chol=180, fbs=0, restecg=0, thalach=150, exang=0,
               oldpeak=1.0, slope=0, ca=0, thal=1)


def test_risk_band_edges():
    assert risk_band(0.44, 0.45, 0.6) == "Low"
    assert risk_band(0.45, 0.45, 0.6) == "Moderate"
    assert risk_band(0.60, 0.45, 0.6) == "High"


@pytest.mark.parametrize("change, expected", [
    ({"chol": 240}, "above the high-risk"), ({"chol": 239}, "borderline"),
    ({"trestbps": 140}, "is high"), ({"trestbps": 130}, "elevated"),
    ({"fbs": 1}, "blood sugar"), ({"exang": 1}, "during exercise"), ({"oldpeak": 2.0}, "ST depression"),
])
def test_each_suggestion_fires_at_its_boundary(change, expected):
    tips = suggestions(HEALTHY | change)
    assert len(tips) == 1 and expected in tips[0]


def test_no_flags_gives_positive_message():
    assert suggestions(HEALTHY) == ["No risk flags in these values: keep up the healthy habits."]


def test_field_names_map_to_form_fields():
    assert field_of("cat__cp_3.0") == "cp"
    assert field_of("num__thalach") == "thalach"
    assert field_of("cat__thal_1.0") == "thal"
    assert set(LABELS) == set(FEATURES)


@pytest.mark.skipif(not MODEL.exists(), reason="run python -m src.evaluate first")
def test_shap_adds_up_to_probability():
    bundle = joblib.load(MODEL)
    df = pd.DataFrame([HEALTHY])[bundle["features"]].astype(float)
    prob = bundle["pipeline"].predict_proba(df)[0, 1]
    explainer = make_explainer(bundle)
    base, contrib = explain(explainer, bundle["pipeline"], df)
    assert set(contrib.index) == set(FEATURES)
    assert base + contrib.sum() == pytest.approx(prob, abs=1e-3)
    # the app and API reuse one explainer: the same patient must get the same bars every time
    pd.testing.assert_series_equal(explain(explainer, bundle["pipeline"], df)[1], contrib)


def test_log_prediction_writes_a_row(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 't.db'}")
    bundle = {"model_name": "rf", "model_version": "test", "threshold": 0.45}
    row_id = log_prediction(HEALTHY, 0.3, "Low", bundle, eng=eng)
    with eng.connect() as c:
        row = c.execute(text("SELECT chol, probability, risk_band FROM predictions WHERE id = :i"), {"i": row_id}).one()
    assert tuple(row) == (180, 0.3, "Low")


def test_database_rejects_out_of_range_age(tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 't.db'}")
    with pytest.raises(Exception):
        log_prediction(HEALTHY | {"age": 500}, 0.3, "Low",
                       {"model_name": "rf", "model_version": "t", "threshold": 0.45}, eng=eng)
