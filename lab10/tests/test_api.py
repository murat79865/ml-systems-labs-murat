"""API tests with FastAPI's TestClient: health, valid prediction, schema of the output, clear 400 errors, logging."""

import json
import os
from pathlib import Path

import numpy as np


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True and body["model_version"]


def test_predict_valid_image(client, fixed):
    images, labels = fixed
    r = client.post("/predict", json={"image": images[0].tolist()})
    assert r.status_code == 200
    body = r.json()
    assert len(body["probabilities"]) == 10
    assert abs(sum(body["probabilities"]) - 1.0) < 1e-4
    assert 0 <= body["predicted_class"] < 10
    assert body["confidence"] == max(body["probabilities"]) or abs(body["confidence"] - max(body["probabilities"])) < 1e-5
    assert body["latency_ms"] >= 0


def test_wrong_shape_returns_400(client):
    r = client.post("/predict", json={"image": np.zeros((10, 10)).tolist()})
    assert r.status_code == 400
    assert "shape" in r.json()["detail"]


def test_out_of_range_returns_400(client):
    r = client.post("/predict", json={"image": np.full((28, 28), 255.0).tolist()})
    assert r.status_code == 400
    assert "[0, 1]" in r.json()["detail"]


def test_missing_field_returns_400(client):
    r = client.post("/predict", json={"pixels": [1, 2, 3]})
    assert r.status_code == 400


def test_not_json_returns_400(client):
    r = client.post("/predict", content=b"not json", headers={"content-type": "application/json"})
    assert r.status_code == 400


def test_every_request_is_logged(client, fixed):
    images, _ = fixed
    log = Path(os.environ["LAB10_LOG_DIR"]) / "requests.jsonl"
    before = len(log.read_text().splitlines()) if log.exists() else 0
    client.post("/predict", json={"image": images[1].tolist()})
    client.post("/predict", json={"image": np.zeros((5, 5)).tolist()})       # rejected: not logged as a prediction
    lines = log.read_text().splitlines()
    assert len(lines) == before + 1
    rec = json.loads(lines[-1])
    for key in ("time", "input_hash", "prediction", "confidence", "latency_ms"):
        assert key in rec
