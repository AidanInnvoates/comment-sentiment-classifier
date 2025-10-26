"""Train and compare sentiment classifiers; persist the best sklearn Pipeline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.preprocess import load_comments_csv, preprocess_dataframe

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEED = int(os.getenv("RANDOM_SEED", "42"))
LABELS = ["negative", "neutral", "positive"]


def build_pipelines(seed: int) -> dict[str, Pipeline]:
    # class_weight='balanced' up-weights minority classes without resampling
    # (keeps train size stable and is reproducible across runs).
    return {
        "logistic_regression": Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=1,
                        max_features=5000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=seed,
                        solver="lbfgs",
                    ),
                ),
            ]
        ),
        "multinomial_nb": Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        min_df=1,
                        max_features=5000,
                        sublinear_tf=True,
                    ),
                ),
                ("clf", MultinomialNB(alpha=0.5)),
            ]
        ),
    }


def evaluate(y_true, y_pred, labels: list[str]) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "per_class": classification_report(
            y_true, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=labels
        ).tolist(),
    }


def plot_confusion_matrix(
    cm: list[list[int]], labels: list[str], out_path: Path, title: str
) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def train(
    data_path: Path,
    models_dir: Path,
    reports_dir: Path,
    seed: int = DEFAULT_SEED,
) -> dict:
    df = preprocess_dataframe(load_comments_csv(str(data_path), require_label=True))
    X = df["comment"]
    y = df["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y
    )

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    results: dict = {
        "seed": seed,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "class_counts": y.value_counts().to_dict(),
        "imbalance_strategy": (
            "LogisticRegression uses class_weight='balanced'. "
            "MultinomialNB relies on TF-IDF frequency; LR is preferred when "
            "class skew is present."
        ),
        "models": {},
    }

    best_name = None
    best_f1 = -1.0
    best_pipeline = None

    for name, pipeline in build_pipelines(seed).items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        metrics = evaluate(y_test, y_pred, LABELS)
        results["models"][name] = metrics
        plot_confusion_matrix(
            metrics["confusion_matrix"],
            LABELS,
            reports_dir / f"confusion_matrix_{name}.png",
            f"Confusion Matrix — {name}",
        )
        if metrics["f1_macro"] > best_f1:
            best_f1 = metrics["f1_macro"]
            best_name = name
            best_pipeline = pipeline

    assert best_pipeline is not None and best_name is not None
    results["best_model"] = best_name
    results["best_f1_macro"] = best_f1
    artifact = models_dir / "sentiment_pipeline.joblib"
    joblib.dump(
        {"pipeline": best_pipeline, "model_name": best_name, "labels": LABELS},
        artifact,
    )
    try:
        results["artifact"] = str(artifact.relative_to(ROOT))
    except ValueError:
        results["artifact"] = str(artifact)

    metrics_path = reports_dir / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Train comment sentiment classifier")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "train.csv")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--reports-dir", type=Path, default=ROOT / "reports")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = parser.parse_args()

    results = train(args.data, args.models_dir, args.reports_dir, seed=args.seed)
    print(json.dumps({"best_model": results["best_model"], "best_f1_macro": results["best_f1_macro"]}, indent=2))


if __name__ == "__main__":
    main()
