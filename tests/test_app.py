"""Runs the Streamlit app headlessly: both pages load, and Estimate risk gives the expected result."""
from pathlib import Path

import pytest
from sqlalchemy import create_engine
from streamlit.testing.v1 import AppTest

import src.db
from app_pages.fields import SAMPLE

APP = str(Path(__file__).resolve().parents[1] / "app.py")
needs_model = pytest.mark.skipif(not (Path(APP).parent / "models" / "model.joblib").exists(),
                                 reason="run python -m src.evaluate first")


@pytest.fixture
def saved(monkeypatch):
    rows = []
    monkeypatch.setattr(src.db, "log_prediction", lambda p, prob, band, bundle: rows.append((p, band)))
    return rows


def submit(at):
    next(b for b in at.button if b.label == "Estimate risk").click()
    return at.run()


@needs_model
def test_sample_patient_gets_low_risk_and_is_saved(saved):
    at = submit(AppTest.from_file(APP, default_timeout=60).run())
    assert not at.exception
    r = at.session_state["result"]
    assert r["band"] == "Low" and r["prob"] == pytest.approx(0.04, abs=0.01)
    assert r["base"] + r["contrib"].sum() == pytest.approx(r["prob"], abs=1e-3)
    assert saved == [(r["patient"], "Low")]
    assert any(e.label == "How the model reached this number" for e in at.expander)


@needs_model
def test_database_failure_still_shows_the_result(monkeypatch):
    def down(*_):
        raise ConnectionError
    monkeypatch.setattr(src.db, "log_prediction", down)
    at = submit(AppTest.from_file(APP, default_timeout=60).run())
    assert not at.exception
    assert at.session_state["result"]["band"] == "Low"
    assert at.toast[0].value.startswith("This estimate couldn't be saved")


@needs_model
def test_public_mode_saves_nothing(saved, monkeypatch):
    monkeypatch.setenv("HDP_PUBLIC", "1")
    at = submit(AppTest.from_file(APP, default_timeout=60).run())
    assert not at.exception and at.session_state["result"]["band"] == "Low"
    assert saved == []
    assert any("Nothing you enter here is saved." in c.value for c in at.caption)
    with pytest.raises(ValueError, match="Could not find a navigation page"):   # History isn't in the menu
        at.switch_page("app_pages/history.py")


def test_streamlit_secret_turns_on_public_mode(monkeypatch):
    monkeypatch.setenv("HDP_PUBLIC", "")   # so the value the app copies in is undone after the test
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["HDP_PUBLIC"] = "1"         # how Streamlit Community Cloud passes it
    at.run()
    assert not at.exception
    with pytest.raises(ValueError, match="Could not find a navigation page"):
        at.switch_page("app_pages/history.py")


def test_how_it_works_page_loads():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.switch_page("app_pages/how_it_works.py").run()
    assert not at.exception
    assert at.title[0].value == "How it works"


def history(monkeypatch, eng):
    monkeypatch.setattr(src.db, "engine", eng)   # a throwaway SQLite database instead of the real one
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.switch_page("app_pages/history.py").run()
    assert not at.exception
    return at


def test_history_lists_saved_estimates(monkeypatch, tmp_path):
    eng = create_engine(f"sqlite:///{tmp_path / 'h.db'}")
    bundle = {"model_name": "random_forest", "model_version": "test", "threshold": 0.45}
    src.db.log_prediction(SAMPLE, 0.22, "Low", bundle, eng)
    src.db.log_prediction(SAMPLE | {"sex": 1, "cp": 3}, 0.81, "High", bundle, eng)
    at = history(monkeypatch, eng)
    assert [m.value for m in at.metric] == ["2", "1", "0", "1"]   # total, low, moderate, high
    table = at.dataframe[0].value
    assert list(table["Risk band"]) == ["High", "Low"]           # newest first
    assert list(table["Chest pain type"]) == ["Asymptomatic", "Typical angina"]   # codes shown as words


def test_history_with_nothing_saved(monkeypatch, tmp_path):
    at = history(monkeypatch, create_engine(f"sqlite:///{tmp_path / 'empty.db'}"))
    assert any("No estimates saved yet" in m.value for m in at.markdown)


def test_history_with_database_down(monkeypatch, tmp_path):
    at = history(monkeypatch, create_engine(f"sqlite:///{tmp_path / 'missing' / 'h.db'}"))   # folder doesn't exist
    assert at.warning[0].value.startswith("The prediction database isn't reachable")
