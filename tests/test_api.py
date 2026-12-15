import pytest
from fastapi.testclient import TestClient

from src import api

pytestmark = pytest.mark.skipif(not api.MODEL_PATH.exists(), reason="run python -m src.evaluate first")
PATIENT = dict(age=50, sex=0, cp=0, trestbps=130, chol=250, fbs=0, restecg=0, thalach=150, exang=0,
               oldpeak=1.0, slope=0, ca=0, thal=1)


@pytest.fixture
def saved(monkeypatch):
    rows = []
    monkeypatch.setattr(api, "log_prediction", lambda p, *a, **k: rows.append(p))   # keep tests out of the real DB
    return rows


@pytest.fixture
def client(saved):
    with TestClient(api.app) as c:
        yield c


def test_predict_returns_full_result(client, saved):
    r = client.post("/predict", json=PATIENT)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["probability"] <= 1
    assert body["risk_band"] in {"Low", "Moderate", "High"}
    assert len(body["contributions"]) == 13
    assert body["base_value"] + sum(c["value"] for c in body["contributions"]) == pytest.approx(
        body["probability"], abs=2e-3)
    assert saved == [PATIENT]
    rest, exercise = body["ecg"]
    assert rest["svg"].startswith("<svg") and exercise["svg"].startswith("<svg")
    assert exercise["caption"] == ("At peak exercise: 150 bpm. The ST segment (red) is 1.0 mm below the dashed "
                                   "baseline and upsloping.")


@pytest.mark.parametrize("bad", [{"age": 500}, {"cp": 4}, {"thal": 0}, {"chol": "high"}])
def test_rejects_invalid_input(client, bad):
    assert client.post("/predict", json=PATIENT | bad).status_code == 422


def test_public_mode_saves_nothing(client, saved, monkeypatch):
    monkeypatch.setattr(api, "PUBLIC", True)
    assert client.post("/predict", json=PATIENT).status_code == 200
    assert saved == []


def test_database_down_still_answers(client, monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("db down")
    monkeypatch.setattr(api, "log_prediction", boom)
    r = client.post("/predict", json=PATIENT)
    assert r.status_code == 200 and r.json()["risk_band"] in {"Low", "Moderate", "High"}
