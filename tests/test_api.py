"""API tests using FastAPI's TestClient (no live server needed)."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.json()["model_loaded"] is True


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["labels"] == ["negative", "neutral", "positive"]


def test_predict_positive():
    r = client.post("/predict", json={"text": "I absolutely love this, fantastic quality!"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "positive"
    assert 0.0 <= body["confidence"] <= 1.0
    assert set(body["probabilities"]) == {"negative", "neutral", "positive"}
    assert abs(sum(body["probabilities"].values()) - 1.0) < 0.01


def test_predict_negative():
    r = client.post("/predict", json={"text": "Terrible quality, awful experience, I hate it"})
    assert r.status_code == 200
    assert r.json()["label"] == "negative"


def test_predict_rejects_empty_text():
    assert client.post("/predict", json={"text": ""}).status_code == 422
    assert client.post("/predict", json={"text": "   "}).status_code == 422


def test_predict_rejects_missing_field():
    assert client.post("/predict", json={}).status_code == 422
    assert client.post("/predict", json={"wrong": "field"}).status_code == 422
