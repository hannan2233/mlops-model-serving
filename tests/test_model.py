"""Tests for training / evaluation — run against the real trained artifact."""
from __future__ import annotations

import json
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "sentiment_model.joblib"
REPORT_PATH = ROOT / "reports" / "evaluation.json"


def test_model_artifact_exists():
    assert MODEL_PATH.exists(), "Run `python -m src.train` first"


def test_model_predicts_known_sentiment():
    model = joblib.load(MODEL_PATH)
    assert model.predict(["I absolutely love this, it is fantastic and amazing"])[0] == "positive"
    assert model.predict(["Terrible quality, a complete waste of money, I hate it"])[0] == "negative"
    assert model.predict(["It arrived on time and the packaging was fine"])[0] == "neutral"


def test_model_probabilities_sum_to_one():
    model = joblib.load(MODEL_PATH)
    probs = model.predict_proba(["This is a perfectly average, ordinary product"])[0]
    assert abs(sum(probs) - 1.0) < 1e-6
    assert set(model.classes_) == {"negative", "neutral", "positive"}


def test_evaluation_report_metrics_are_real_and_sane():
    assert REPORT_PATH.exists(), "Run `python -m src.train` first"
    m = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    # Real measured metrics on the held-out template split; a broken
    # pipeline would not clear these floors on this dataset.
    assert m["n_test"] > 0
    assert m["n_train"] + m["n_test"] == m["n_total"] == 360
    assert 0.6 <= m["accuracy"] <= 1.0
    assert 0.6 <= m["f1_macro"] <= 1.0
    assert set(m["per_class"]) == {"negative", "neutral", "positive"}
    for per in m["per_class"].values():
        assert per["support"] > 0
        assert 0.0 <= per["f1_score"] <= 1.0
