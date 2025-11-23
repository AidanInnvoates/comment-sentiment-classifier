"""Unit tests for preprocess and predict smoke."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.preprocess import clean_text, preprocess_dataframe
from src.predict import predict_dataframe
from src.train import train

ROOT = Path(__file__).resolve().parents[1]


def test_clean_text_strips_urls_and_normalizes() -> None:
    raw = "  Check https://example.com NOW!!!  "
    assert clean_text(raw) == "check now!!!"


def test_clean_text_handles_missing() -> None:
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_preprocess_drops_duplicates_and_empty() -> None:
    df = pd.DataFrame(
        {
            "comment": ["Great!", "Great!", "", "  ", "Okay"],
            "likes": [1, 2, 3, 4, 5],
            "sentiment": ["positive", "positive", "neutral", "neutral", "neutral"],
        }
    )
    out = preprocess_dataframe(df)
    assert len(out) == 2
    assert set(out["comment"]) == {"great!", "okay"}


def test_train_and_predict_smoke(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    reports_dir = tmp_path / "reports"
    results = train(
        ROOT / "data" / "train.csv",
        models_dir,
        reports_dir,
        seed=42,
    )
    assert results["best_model"] in {"logistic_regression", "multinomial_nb"}
    assert (models_dir / "sentiment_pipeline.joblib").exists()
    assert (reports_dir / "metrics.json").exists()

    import joblib

    artifact = joblib.load(models_dir / "sentiment_pipeline.joblib")
    sample = pd.DataFrame(
        {"comment": ["Absolutely love this!", "Terrible waste of money."], "likes": [10, 1]}
    )
    preds = predict_dataframe(sample, artifact)
    assert list(preds.columns) == ["comment", "likes", "sentiment", "confidence"]
    assert preds["sentiment"].iloc[0] == "positive"
    assert preds["sentiment"].iloc[1] == "negative"
    assert (preds["confidence"] > 0).all()
