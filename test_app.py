"""Integration test: menjalankan seluruh skrip Streamlit tanpa browser (AppTest)."""
import os

import pytest
from streamlit.testing.v1 import AppTest

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


@pytest.fixture()
def app(synthetic_csv, monkeypatch):
    monkeypatch.setenv("IHSG_OFFLINE", "1")
    monkeypatch.setenv("IHSG_CSV_PATH", synthetic_csv)
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    return at


def test_app_runs_end_to_end(app):
    assert not app.exception
    assert len(app.error) == 0
    labels = [m.label for m in app.metric]
    assert any("Ramalan volatilitas" in l for l in labels)
    assert any("VaR" in l for l in labels)
    assert any("CSV cadangan" in md.value for md in app.markdown)


def test_switch_model_and_confidence(app):
    app.selectbox(key="model").set_value("M1").run()
    assert not app.exception
    app.radio(key="confidence").set_value(0.99).run()
    assert not app.exception
    assert any("VaR 99%" in m.label for m in app.metric)


def test_multi_step_horizon(app):
    app.slider(key="horizon").set_value(5).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 5


def test_missing_data_shows_error(monkeypatch, tmp_path):
    monkeypatch.setenv("IHSG_OFFLINE", "1")
    monkeypatch.setenv("IHSG_CSV_PATH", str(tmp_path / "tidak_ada.csv"))
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert len(at.error) == 1
    assert "gagal dimuat" in at.error[0].value
