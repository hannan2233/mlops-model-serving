# Data

`sentiment.csv` — 360 rows, 120 per class (`positive` / `negative` / `neutral`),
columns `text,label`.

It is a bundled sample dataset generated deterministically by
`src/generate_data.py` from hand-written review-sentence templates, so the
repo trains end-to-end with no download. Regenerate it with:

```bash
python -m src.generate_data
```

To train on real data, replace this file with any CSV that has `text`
and `label` columns and re-run `python -m src.train` — no code changes
needed.
