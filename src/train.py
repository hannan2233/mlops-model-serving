"""Train the sentiment classifier and evaluate it on a held-out test set.

Pipeline: TF-IDF (word 1-2 grams) -> Logistic Regression.
This is a deliberately small, fast, CPU-only baseline that is easy to
serve, reproduce and beat — the point of the repo is the MLOps loop
(train -> evaluate -> serve -> test -> ship), not squeezing the last
point of accuracy out of a toy dataset.

Split: template-based, not a random row split. Rows built from
templates 0-13 per class are the training set; rows built from
templates 14-19 per class are the held-out test set, so the test
sentences use base phrasing the model never saw in training. A random
row split would leak near-duplicate sentences across the split and
inflate the score (it scored 1.0000 that way — see git history).

Outputs (all written by this script, nothing hand-edited):
    models/sentiment_model.joblib   trained sklearn Pipeline
    models/labels.json              class labels in pipeline order
    reports/evaluation.json         machine-readable metrics
    reports/evaluation.md           human-readable evaluation report

Usage:
    python -m src.train
    python -m src.train --data data/sentiment.csv
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.pipeline import Pipeline

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "sentiment.csv"
DEFAULT_MODEL = ROOT / "models" / "sentiment_model.joblib"
LABELS = ["negative", "neutral", "positive"]


def build_pipeline() -> Pipeline:
    """TF-IDF + logistic regression. Deterministic (fixed random_state).

    No stop-word removal: sentiment hinges on negations ("not worth it",
    "never disappoints"), which the default English stop list would
    delete. C=1.0 is scikit-learn's default — no test-set tuning.
    """
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), max_features=5000,
            lowercase=True, sublinear_tf=True, min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
    ])


N_TRAIN_TEMPLATES = 14  # templates 0-13 per class -> train; 14-19 -> test


def train(data_path: Path, model_path: Path, seed: int = 42) -> dict:
    """Train, evaluate on the held-out split, persist model + reports."""
    df = pd.read_csv(data_path)
    assert {"text", "label"}.issubset(df.columns), "CSV needs text,label columns"
    df = df.dropna(subset=["text", "label"])
    log.info("Loaded %d rows from %s", len(df), data_path)
    log.info("Class counts: %s", df["label"].value_counts().to_dict())

    if "template_id" in df.columns:
        # Template-based split: unseen phrasing in the test set.
        test_mask = df["template_id"] >= N_TRAIN_TEMPLATES
        split_desc = (f"template-based (templates 0-{N_TRAIN_TEMPLATES - 1} train, "
                      f"{N_TRAIN_TEMPLATES}-19 test)")
    else:
        # Fallback for external CSVs without template_id: stratified split.
        from sklearn.model_selection import train_test_split
        idx_train, idx_test = train_test_split(
            df.index, test_size=0.2, random_state=seed, stratify=df["label"])
        test_mask = df.index.isin(idx_test)
        split_desc = "stratified random 80/20"
    X_train, y_train = df.loc[~test_mask, "text"], df.loc[~test_mask, "label"]
    X_test, y_test = df.loc[test_mask, "text"], df.loc[test_mask, "label"]
    log.info("Train: %d rows | Test: %d rows (%s)", len(X_train), len(X_test), split_desc)

    model = build_pipeline()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    report = classification_report(y_test, y_pred, labels=LABELS,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=LABELS)
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "per_class": {
            label: {
                "precision": float(report[label]["precision"]),
                "recall": float(report[label]["recall"]),
                "f1_score": float(report[label]["f1-score"]),
                "support": int(report[label]["support"]),
            } for label in LABELS
        },
        "confusion_matrix": {"labels": LABELS, "matrix": cm.tolist()},
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
        "n_total": int(len(df)), "split": split_desc, "seed": seed,
        "model": "TfidfVectorizer(ngram 1-2, max_features=5000, sublinear_tf, no stop-word removal) + LogisticRegression(C=1.0)",
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    (model_path.parent / "labels.json").write_text(
        json.dumps({"labels": LABELS}, indent=2), encoding="utf-8")
    log.info("Saved model to %s", model_path)

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "evaluation.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8")
    (reports_dir / "evaluation.md").write_text(
        render_report(metrics), encoding="utf-8")
    log.info("Saved reports to %s", reports_dir)

    log.info("Accuracy: %.4f | F1 (macro): %.4f | Precision (macro): %.4f "
             "| Recall (macro): %.4f",
             metrics["accuracy"], metrics["f1_macro"],
             metrics["precision_macro"], metrics["recall_macro"])
    return metrics


def render_report(m: dict) -> str:
    """Render the human-readable evaluation report from measured metrics."""
    rows = "\n".join(
        f"| {label} | {v['precision']:.4f} | {v['recall']:.4f} | "
        f"{v['f1_score']:.4f} | {v['support']} |"
        for label, v in m["per_class"].items())
    cm_rows = "\n".join(
        f"| {label} | " + " | ".join(str(x) for x in row) + " |"
        for label, row in zip(m["confusion_matrix"]["labels"],
                              m["confusion_matrix"]["matrix"]))
    return f"""# Model Evaluation Report

Generated by `python -m src.train` on the held-out test split.
No numbers here are hand-written — they are the measured results of
that run.

- **Dataset:** `data/sentiment.csv` — {m["n_total"]} labelled rows
- **Split:** {m["n_train"]} train / {m["n_test"]} test — {m["split"]}
- **Model:** {m["model"]}

## Overall metrics

| Metric | Value |
|---|---|
| Accuracy | {m["accuracy"]:.4f} |
| Precision (macro) | {m["precision_macro"]:.4f} |
| Recall (macro) | {m["recall_macro"]:.4f} |
| F1 (macro) | {m["f1_macro"]:.4f} |
| F1 (weighted) | {m["f1_weighted"]:.4f} |

## Per-class metrics

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
{rows}

## Confusion matrix

Rows = true label, columns = predicted label.

| True \\ Pred | negative | neutral | positive |
|---|---:|---:|---:|
{cm_rows}

## Reading the result

The model is a TF-IDF + logistic-regression baseline on a small
bundled sample dataset. Accuracy and macro-F1 in this range are
expected for a 360-row sample; the value of this repo is the
reproducible train → evaluate → serve loop, and this baseline is
the number to beat when the dataset is swapped for real data.
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the sentiment model.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    train(args.data, args.model)


if __name__ == "__main__":
    main()
