"""Predict sentiment for a new comments CSV using the saved pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.preprocess import load_comments_csv, preprocess_dataframe

ROOT = Path(__file__).resolve().parents[1]


def load_artifact(path: Path) -> dict:
    artifact = joblib.load(path)
    if "pipeline" not in artifact:
        raise ValueError(f"Invalid artifact at {path}: missing 'pipeline'")
    return artifact


def predict_dataframe(df: pd.DataFrame, artifact: dict) -> pd.DataFrame:
    pipeline = artifact["pipeline"]
    prepared = preprocess_dataframe(df, drop_empty=False)
    texts = prepared["comment"].tolist()
    preds = pipeline.predict(texts)
    if hasattr(pipeline, "predict_proba"):
        proba = pipeline.predict_proba(texts)
        confidence = proba.max(axis=1)
    else:
        confidence = [1.0] * len(texts)

    out = prepared.copy()
    out["sentiment"] = preds
    out["confidence"] = [round(float(c), 4) for c in confidence]
    return out[["comment", "likes", "sentiment", "confidence"]]


def predict(input_path: Path, output_path: Path, model_path: Path) -> pd.DataFrame:
    artifact = load_artifact(model_path)
    df = load_comments_csv(str(input_path), require_label=False)
    result = predict_dataframe(df, artifact)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict comment sentiment")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / "models" / "sentiment_pipeline.joblib",
    )
    args = parser.parse_args()
    result = predict(args.input, args.output, args.model)
    print(f"Wrote {len(result)} predictions to {args.output}")


if __name__ == "__main__":
    main()
