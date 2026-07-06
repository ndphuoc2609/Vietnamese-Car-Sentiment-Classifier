"""Train and evaluate the Vietnamese car sentiment classifier."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from app.logging_config import (
    SYSTEM_LOGGER_NAME,
    TRAIN_RESULT_LOGGER_NAME,
    configure_logging,
)
from app.text_preprocessing import normalize_for_model


VALID_LABELS = {"positive", "negative", "neutral"}
system_logger = logging.getLogger(SYSTEM_LOGGER_NAME)
train_result_logger = logging.getLogger(TRAIN_RESULT_LOGGER_NAME)


def load_dataset(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    missing = {"text", "label"} - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    data = data[["text", "label"]].copy()
    data["text"] = data["text"].fillna("").astype(str).map(normalize_for_model)
    data["label"] = data["label"].fillna("").astype(str).str.strip()
    data = data[data["text"] != ""]

    invalid_labels = sorted(set(data["label"]) - VALID_LABELS)
    if invalid_labels:
        raise ValueError(f"Invalid labels found: {invalid_labels}")
    if data.empty:
        raise ValueError("Dataset is empty after cleaning")
    return data


def build_pipeline(max_features: int) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=2,
                    max_features=max_features,
                    lowercase=True,
                    strip_accents=None,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=42,
                ),
            ),
        ]
    )


def train(args: argparse.Namespace) -> dict:
    configure_logging(getattr(args, "log_dir", None))
    system_logger.info(
        "Training started dataset=%s validation_size=%s max_features=%s seed=%s",
        args.data,
        args.validation_size,
        args.max_features,
        args.seed,
    )

    data = load_dataset(args.data)
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        data["text"],
        data["label"],
        test_size=args.validation_size,
        random_state=args.seed,
        stratify=data["label"],
    )

    pipeline = build_pipeline(max_features=args.max_features)
    pipeline.fit(train_texts, train_labels)

    predictions = pipeline.predict(val_texts)
    labels = sorted(VALID_LABELS)
    metrics = {
        "model_type": "char_wb_tfidf_logistic_regression",
        "dataset": str(args.data),
        "seed": args.seed,
        "train_size": int(len(train_texts)),
        "validation_size": int(len(val_texts)),
        "label_distribution": data["label"].value_counts().sort_index().to_dict(),
        "accuracy": accuracy_score(val_labels, predictions),
        "macro_f1": f1_score(val_labels, predictions, average="macro"),
        "classification_report": classification_report(
            val_labels,
            predictions,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),
        "confusion_matrix": {
            "labels": labels,
            "matrix": confusion_matrix(val_labels, predictions, labels=labels).tolist(),
        },
    }

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, args.model_out)

    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    train_result_logger.info(
        "dataset=%s seed=%s train_size=%s validation_size=%s accuracy=%.4f "
        "macro_f1=%.4f model_out=%s metrics_out=%s",
        args.data,
        args.seed,
        metrics["train_size"],
        metrics["validation_size"],
        metrics["accuracy"],
        metrics["macro_f1"],
        args.model_out,
        args.metrics_out,
    )
    system_logger.info(
        "Training completed dataset=%s accuracy=%.4f macro_f1=%.4f",
        args.data,
        metrics["accuracy"],
        metrics["macro_f1"],
    )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/vi_car_sentiment_mock.csv"))
    parser.add_argument("--model-out", type=Path, default=Path("models/sentiment_pipeline.joblib"))
    parser.add_argument("--metrics-out", type=Path, default=Path("models/metrics.json"))
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--max-features", type=int, default=60000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log-dir", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        metrics = train(args)
    except Exception:
        configure_logging(args.log_dir)
        system_logger.exception("Training failed")
        raise
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Macro F1:  {metrics['macro_f1']:.4f}")
    print("Saved model and metrics.")


if __name__ == "__main__":
    main()
