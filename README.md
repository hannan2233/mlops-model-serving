# MLOps Model Serving — Sentiment Classifier

A complete, working end-to-end MLOps loop for a text-classification model:
**train → evaluate → serve (REST API) → test → ship (Docker + CI)**.

- **Model:** TF-IDF (word 1–2 grams, sublinear TF, no stop-word removal —
  sentiment hinges on negations like *"not worth it"*) + logistic regression
  (scikit-learn, `C=1.0`, the library default — no test-set tuning).
- **Task:** 3-class sentiment classification — `negative` / `neutral` / `positive`.
- **Data:** bundled sample dataset, `data/sentiment.csv` — 360 labelled
  review sentences, 120 per class, generated deterministically by
  `src/generate_data.py` (see `data/README.md`). Swap it for any CSV with
  `text` and `label` columns and re-run training; no code changes needed.
- **Serving:** FastAPI with `/health` and `/predict`, request validation
  (Pydantic), structured logging, Docker + docker-compose, GitHub Actions CI.

## Architecture

```mermaid
flowchart LR
    A["data/sentiment.csv\n360 labelled rows"] --> B["src/train.py\nTF-IDF + LogReg"]
    B --> C["models/sentiment_model.joblib"]
    B --> D["reports/evaluation.json\nreports/evaluation.md"]
    C --> E["app/main.py\nFastAPI: /health, /predict"]
    E --> F["Client\ncurl / Python / any HTTP"]
    B -. "CI retrains & tests" .-> G["GitHub Actions\npytest + API smoke test"]
    E -. "containerised" .-> H["Docker / docker-compose\nport 8000"]
```

## Project structure

```
├── app/
│   └── main.py               # FastAPI app: /health, /predict, /
├── src/
│   ├── generate_data.py      # Deterministic generator for data/sentiment.csv
│   ├── train.py              # Train + evaluate + save model & reports
│   └── evaluate.py           # Re-evaluate the saved artifact (no retraining)
├── tests/
│   ├── test_api.py           # API tests via FastAPI TestClient
│   └── test_model.py         # Model artifact + evaluation-report tests
├── data/
│   ├── sentiment.csv         # Bundled sample dataset (360 rows)
│   └── README.md
├── models/
│   ├── sentiment_model.joblib
│   └── labels.json
├── reports/
│   ├── evaluation.json       # Machine-readable metrics (generated)
│   └── evaluation.md         # Human-readable report (generated)
├── .github/workflows/ci.yml  # Train -> evaluate -> pytest -> API smoke test
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── Makefile                  # data / train / evaluate / test / serve shortcuts
```

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# (Optional) regenerate the sample dataset
python -m src.generate_data

# Train + evaluate — writes models/ and reports/
python -m src.train

# Re-evaluate the saved model without retraining
python -m src.evaluate

# Run the tests
pytest -q

# Serve locally
uvicorn app.main:app --host 0.0.0.0 --port 8000
# Interactive docs: http://localhost:8000/docs
```

## Serve with Docker

```bash
docker compose up --build -d
curl http://localhost:8000/health
docker compose down
```

> Note: Docker was not installed on the machine this repo was built on,
> so the `Dockerfile` / `docker-compose.yml` are provided and syntax-checked
> but the image build itself was not run there. CI (`.github/workflows/ci.yml`)
> exercises the train → evaluate → test → API smoke-test path on every push.

## API

### `GET /health`

```bash
curl http://localhost:8000/health
```

```json
{"status": "ok", "model_loaded": true, "model_path": "/home/hatch/workspace/github/mlops-model-serving/models/sentiment_model.joblib"}
```

### `POST /predict`

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text": "I absolutely love this product, it works perfectly!"}'
```

Real response from the smoke test against the locally served model:

```json
{"label": "positive", "confidence": 0.6303, "probabilities": {"negative": 0.1813, "neutral": 0.1884, "positive": 0.6303}}
```

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"text": "Terrible quality, awful experience, I hate it"}'
```

```json
{"label": "negative", "confidence": 0.6105, "probabilities": {"negative": 0.6105, "neutral": 0.1654, "positive": 0.2241}}
```

Validation: empty / whitespace-only text and missing `text` are rejected
with HTTP 422; if the model artifact is missing, `/predict` returns 503
and `/health` reports `"model_loaded": false`.

## Evaluation results (measured, not estimated)

Run on 2026-12-02 by `python -m src.train` on this machine.
Full report: [`reports/evaluation.md`](reports/evaluation.md),
machine-readable: [`reports/evaluation.json`](reports/evaluation.json).

**Split — template-based, not random.** Rows built from templates 0–13 per
class are the training set (244 rows); rows built from templates 14–19 per
class are the held-out test set (116 rows), so test sentences use base
phrasing the model never saw in training. A plain random row split leaked
near-duplicate sentences across the split and scored 1.0000 — that result
was discarded as untrustworthy, and the split was changed instead of
reporting it.

| Metric | Value |
|---|---|
| Accuracy | **0.6897** |
| Precision (macro) | **0.7171** |
| Recall (macro) | **0.7319** |
| F1 (macro) | **0.6899** |
| F1 (weighted) | 0.6828 |

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| negative | 0.6750 | 0.6750 | 0.6750 | 40 |
| neutral | 0.5833 | 1.0000 | 0.7368 | 28 |
| positive | 0.8929 | 0.5208 | 0.6579 | 48 |

Confusion matrix (rows = true, columns = predicted: negative / neutral / positive):

| True \ Pred | negative | neutral | positive |
|---|---:|---:|---:|
| negative | 27 | 10 | 3 |
| neutral | 0 | 28 | 0 |
| positive | 13 | 10 | 25 |

**Reading the result.** Neutral is perfectly recalled (all 28 found) but
over-predicted (precision 0.58); positive is precise (0.89) but often
missed (recall 0.52) — positive reviews get confused with neutral.
That is the honest behaviour of a 244-row TF-IDF baseline on unseen
phrasing, and it is the number to beat: swap in a larger real dataset,
or a small Hugging Face transformer, and the same train → evaluate →
serve loop measures the improvement. Cross-validation on the training
set alone was saturated (~0.99 macro-F1) because training templates
repeat — another reason the template-held-out test set is the number
that counts.

## Tests

10 tests, all passing (`pytest -q` → `10 passed`):

- `tests/test_model.py` (4): artifact exists, known positive/negative/neutral
  sentences classify correctly, probabilities sum to 1, evaluation report
  metrics are present and sane.
- `tests/test_api.py` (6): `/health`, `/`, `/predict` positive & negative,
  empty text → 422, missing field → 422.

## What I would do next

1. Replace the sample CSV with a real labelled dataset (e.g. a Hugging Face
   sentiment dataset) and re-run `python -m src.train` — the loop is unchanged.
2. Try a small transformer (e.g. `distilbert-base-uncased-finetuned-sst-2-english`)
   behind the same `/predict` contract and compare macro-F1 in `reports/`.
3. Add model versioning (MLflow or a `models/` registry with a manifest),
   request logging to a file, and a `/predict` latency metric.
4. Pin the model artifact hash in CI and fail the build if the evaluation
   report regresses below an agreed F1 floor.

## License

MIT — see [`LICENSE`](LICENSE).
