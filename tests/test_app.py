"""Runs the Streamlit app headlessly: both pages load, and Estimate risk gives the expected result."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import src.db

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


def test_streamlit_secret_turns_on_public_mode(monkeypatch):
    monkeypatch.setenv("HDP_PUBLIC", "")   # so the value the app copies in is undone after the test
    at = AppTest.from_file(APP, default_timeout=60)
    at.secrets["HDP_PUBLIC"] = "1"         # how Streamlit Community Cloud passes it
    at.run()
    assert not at.exception
    assert any("Nothing you enter here is saved." in c.value for c in at.caption)


def test_how_it_works_page_loads():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.switch_page("app_pages/how_it_works.py").run()
    assert not at.exception
    assert at.title[0].value == "How it works"
