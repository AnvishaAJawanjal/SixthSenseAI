from pathlib import Path
from streamlit.testing.v1 import AppTest
from fastapi.testclient import TestClient
from sixth_sense.api import app


ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_loads(monkeypatch):
    client = TestClient(app)

    monkeypatch.setattr(
        "requests.get",
        lambda url, **kwargs: client.get(
            url.removeprefix("http://127.0.0.1:8000")
        )
    )

    dashboard = AppTest.from_file(
        ROOT / "sixth_sense/dashboard.py",
        default_timeout=30
    ).run()

    assert not dashboard.exception


def test_scenario_selection(monkeypatch):
    client = TestClient(app)

    monkeypatch.setattr(
        "requests.get",
        lambda url, **kwargs: client.get(
            url.removeprefix("http://127.0.0.1:8000")
        )
    )

    dashboard = AppTest.from_file(
        ROOT / "sixth_sense/dashboard.py",
        default_timeout=30
    ).run()

    dashboard.selectbox[0].set_value("corrupted").run()

    assert not dashboard.exception
    assert dashboard.metric[1].value == "FAIL"
    assert dashboard.metric[3].value == "HIGH"