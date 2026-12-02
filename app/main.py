"""FastAPI serving app for the sentiment classifier.

Endpoints:
    GET  /health    liveness + model-loaded status (no model needed)
    POST /predict   {"text": "..."} -> {"label", "confidence", "probabilities"}
    GET  /          service info

The model is loaded once at startup from models/sentiment_model.joblib.
If the artifact is missing the app still starts (so /health can report
the problem) and /predict returns 503 until a model is trained.
Run with:  uvicorn app.main:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "sentiment_model.joblib"
LABELS_PATH = ROOT / "models" / "labels.json"

_model = None  # loaded lazily / at startup; see load_model()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_model()
    yield


app = FastAPI(title="Sentiment Classifier API",
              description="TF-IDF + logistic-regression sentiment classifier "
                          "(negative / neutral / positive).",
              version="1.0.0",
              lifespan=lifespan)


def load_model():
    """Load the trained pipeline once; returns None if artifact is absent."""
    global _model
    if _model is not None:
        return _model
    if not MODEL_PATH.exists():
        log.warning("Model artifact not found at %s — train first.", MODEL_PATH)
        return None
    _model = joblib.load(MODEL_PATH)
    log.info("Loaded model from %s", MODEL_PATH)
    return _model


def _labels() -> list[str]:
    if LABELS_PATH.exists():
        return json.loads(LABELS_PATH.read_text(encoding="utf-8"))["labels"]
    return ["negative", "neutral", "positive"]


class PredictRequest(BaseModel):
    """Single text to classify. Empty / whitespace-only text is rejected."""
    text: str = Field(..., min_length=1, max_length=5000,
                      description="Text to classify, e.g. a review sentence.",
                      examples=["I absolutely love this product, it works perfectly!"])


class PredictResponse(BaseModel):
    label: str
    confidence: float
    probabilities: dict[str, float]


@app.get("/health")
def health() -> dict:
    """Liveness probe. `model_loaded` tells callers if /predict will work."""
    return {"status": "ok", "model_loaded": load_model() is not None,
            "model_path": str(MODEL_PATH)}


@app.get("/")
def root() -> dict:
    return {"service": "sentiment-classifier", "version": "1.0.0",
            "labels": _labels(),
            "endpoints": ["/health", "/predict"],
            "docs": "/docs"}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    model = load_model()
    if model is None:
        raise HTTPException(status_code=503,
                            detail="Model not loaded — run `python -m src.train` first.")
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Text must not be blank.")
    label = str(model.predict([text])[0])
    probs = model.predict_proba([text])[0]
    labels = list(model.classes_)
    probabilities = {lbl: round(float(p), 4) for lbl, p in zip(labels, probs)}
    confidence = probabilities[label]
    log.info("predict label=%s confidence=%.3f text=%.60r", label, confidence, text)
    return PredictResponse(label=label, confidence=confidence,
                           probabilities=probabilities)
