"""Model loading, input cleaning, and prediction helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib

from app.text_preprocessing import clean_text, normalize_for_model


DEFAULT_MODEL_PATH = Path(os.getenv("MODEL_PATH", "models/sentiment_pipeline.joblib"))
MAX_TEXT_CHARS = int(os.getenv("MAX_TEXT_CHARS", "2000"))
MIN_CONFIDENCE = float(os.getenv("MIN_CONFIDENCE", "0.4"))
FALLBACK_LABEL = "neutral"


class ModelNotLoadedError(RuntimeError):
    """Raised when the trained model artifact is not available."""


class PredictionInputError(ValueError):
    """Raised when the request text cannot be classified."""


def normalize_text(raw_text: str) -> tuple[str, bool]:
    text = clean_text(raw_text)

    truncated = False
    if len(text) > MAX_TEXT_CHARS:
        text = text[:MAX_TEXT_CHARS].rstrip()
        truncated = True
    return text, truncated


class SentimentService:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.model_path = model_path
        self._model: Any | None = None

    def load(self) -> Any:
        if self._model is None:
            if not self.model_path.exists():
                raise ModelNotLoadedError(
                    f"Model file not found at {self.model_path}. "
                    "Run `python scripts/train.py` before starting predictions."
                )
            self._model = joblib.load(self.model_path)
        return self._model

    def predict(self, raw_text: str) -> dict[str, Any]:
        text, truncated = normalize_text(raw_text)
        if not text:
            raise PredictionInputError("Text must not be empty after normalization.")

        model = self.load()
        model_text = normalize_for_model(text)
        probabilities = model.predict_proba([model_text])[0]
        classes = list(model.classes_)
        scores = {
            label: round(float(probability), 6)
            for label, probability in zip(classes, probabilities)
        }
        label = max(scores, key=scores.get)
        if scores[label] < MIN_CONFIDENCE:
            label = FALLBACK_LABEL

        return {
            "label": label,
            "confidence": scores[label],
            "scores": scores,
            "truncated": truncated,
        }
