# Comment Sentiment Classifier

Train an sklearn pipeline to label comments `positive` / `negative` / `neutral`, then predict on a new CSV.

Train CSV needs `comment` and `sentiment`. Output adds `sentiment` and `confidence`.

## Setup

```bash
docker compose build
```

## Train / predict

```bash
docker compose run --rm ml python -m src.train --data data/train.csv
docker compose run --rm ml python -m src.predict --input data/new.csv --output outputs/preds.csv
```

## Tests

```bash
docker compose run --rm ml pytest -q
```
