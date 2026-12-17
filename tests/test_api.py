import json

import pytest
from fastapi.testclient import TestClient

from api.schemas import Application

EXAMPLE = Application.model_config["json_schema_extra"]["example"]


@pytest.fixture()
def client(model_files, tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(model_files / "model.joblib"))
    monkeypatch.setenv("METADATA_PATH", str(model_files / "metadata.json"))
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(tmp_path / "predictions.jsonl"))
    from api.main import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict(client):
    r = client.post("/predict", json=EXAMPLE)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["fraud_probability"] <= 1
    assert body["decision"] in {"accept", "review"}
    assert body["is_fraud"] == (body["fraud_probability"] >= body["threshold"])


def test_predict_batch_and_logging(client, tmp_path):
    r = client.post("/predict/batch", json={"applications": [EXAMPLE, EXAMPLE]})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 2
    lines = (tmp_path / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2 and "features" in json.loads(lines[0])


def test_invalid_input_rejected(client):
    bad = {**EXAMPLE, "name_email_similarity": 2.0}
    assert client.post("/predict", json=bad).status_code == 422
    missing = {k: v for k, v in EXAMPLE.items() if k != "income"}
    assert client.post("/predict", json=missing).status_code == 422


def test_model_info_and_metrics(client):
    info = client.get("/model-info").json()
    assert info["model_version"] == "test"
    client.post("/predict", json=EXAMPLE)
    assert "fraud_predictions_total" in client.get("/metrics/").text
