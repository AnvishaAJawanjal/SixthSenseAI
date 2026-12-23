from fastapi.testclient import TestClient

from sixth_sense.api import app

client = TestClient(app)


def test_health():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["status"] == "online"


def test_baseline():
    response = client.get("/baseline")
    assert response.status_code == 200
    assert "logistic_regression" in response.json()


def test_incidents():
    response = client.get("/incidents")
    assert response.status_code == 200
    assert len(response.json()) == 5


def test_corrupted_data():
    response = client.get("/incidents/corrupted")
    assert response.json()["severity"] == "HIGH"


def test_model_degradation():
    response = client.get("/incidents/degraded_labeled")
    assert response.json()["incident"] == "MODEL_DEGRADATION"


def test_invalid_scenario():
    response = client.get("/incidents/unknown")
    assert response.status_code == 422


def test_retraining():
    response = client.get("/retraining")
    assert response.status_code == 200
    assert response.json()["comparison"]["decision"] in [
        "REVIEW_REQUIRED", "REJECTED"
    ]