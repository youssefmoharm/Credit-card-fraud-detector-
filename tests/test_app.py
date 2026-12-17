"""Smoke test of the Streamlit UI using Streamlit's AppTest harness."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")


def test_full_flow_with_synthetic_data():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert "FraudGuard" in at.title[0].value

    at.button[0].click().run()  # "Use synthetic demo data"
    assert not at.exception
    assert any("Data is ready" in s.value for s in at.success)

    at.sidebar.radio[0].set_value("3. Training").run()
    train = [b for b in at.button if b.label == "Train models"][0]
    train.click().run()
    assert not at.exception
    assert at.session_state.run is not None
    assert len(at.dataframe) >= 1

    for page in ("2. Exploration", "4. Evaluation", "5. Predict"):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception, page


def test_pages_warn_without_data():
    at = AppTest.from_file(APP, default_timeout=60).run()
    for page in ("2. Exploration", "3. Training", "4. Evaluation", "5. Predict"):
        at.sidebar.radio[0].set_value(page).run()
        assert not at.exception
        assert at.warning, page
