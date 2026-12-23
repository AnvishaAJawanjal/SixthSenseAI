from pathlib import Path
from fastapi.testclient import TestClient
from sixth_sense.api import app

client = TestClient(app)


def upload(name):
    data = Path(f"data/monitoring/{name}.csv").read_bytes()
    return client.post(
        "/monitor",
        content=data,
        headers={"Content-Type": "text/csv"}
    )


def test_drifted_upload():
    r = upload("drifted")
    assert r.status_code == 200
    assert r.json()["report"]["incident"] == "DATA_DRIFT"


def test_corrupted_upload():
    r = upload("corrupted")
    assert r.status_code == 200
    assert r.json()["report"]["severity"] == "HIGH"


def test_empty_upload():
    assert client.post("/monitor", content=b"").status_code == 400


def test_oversized_upload():
    assert client.post(
        "/monitor", content=b"x" * 2097153
    ).status_code == 413