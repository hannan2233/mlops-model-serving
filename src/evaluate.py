"""Re-evaluate a saved model on the held-out test split.

Reproduces the exact template-based split used by `src.train`
(templates 14-19 per class are the test set), loads
`models/sentiment_model.joblib`, and prints the classification report.
Useful as a standalone check that the shipped artifact actually
performs as reported, without retraining.

Usage:
    python -m src.evaluate
    python -m src.evaluate --model models/sentiment_model.joblib
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import classification_report

from src.train import N_TRAIN_TEMPLATES

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
LABELS = ["negative", "neutral", "positive"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a saved model.")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "sentiment.csv")
    parser.add_argument("--model", type=Path, default=ROOT / "models" / "sentiment_model.joblib")
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model} — run `python -m src.train` first.")
    model = joblib.load(args.model)
    df = pd.read_csv(args.data).dropna(subset=["text", "label"])
    if "template_id" in df.columns:
        test_df = df[df["template_id"] >= N_TRAIN_TEMPLATES]
    else:
        raise SystemExit("CSV has no template_id column — cannot reproduce the split.")
    y_pred = model.predict(test_df["text"])
    print(classification_report(test_df["label"], y_pred, labels=LABELS, zero_division=0))
    log.info("Evaluated %d held-out rows.", len(test_df))


if __name__ == "__main__":
    main()
