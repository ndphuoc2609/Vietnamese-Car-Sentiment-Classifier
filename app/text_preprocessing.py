"""Text preprocessing shared by training and prediction."""

from __future__ import annotations

import re
import unicodedata


CAR_MODEL_TOKEN = "car_model"

CAR_MODEL_NAMES = [
    "Toyota Corolla Cross",
    "Toyota Vios",
    "Honda City",
    "Honda CR-V",
    "Mazda CX-5",
    "Mazda CX5",
    "Mazda CX 5",
    "Mazda 3",
    "Hyundai Accent",
    "Hyundai Tucson",
    "Kia Carnival",
    "Kia Seltos",
    "Ford Everest",
    "Ford Ranger",
    "Mitsubishi Outlander",
    "Mitsubishi Xpander",
    "VinFast VF 3",
    "VinFast VF3",
    "VinFast VF 5",
    "VinFast VF5",
    "VinFast VF 6",
    "VinFast VF6",
    "VinFast VF 8",
    "VinFast VF8",
    "Peugeot 3008",
    "Nissan Kicks",
    "Suzuki XL7",
    "CX-5",
    "CX5",
    "VF 3",
    "VF3",
    "VF 5",
    "VF5",
    "VF 6",
    "VF6",
    "VF 8",
    "VF8",
]

CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
SPACE_RE = re.compile(r"\s+")
CAR_MODEL_RE = re.compile(
    r"(?<!\w)("
    + "|".join(re.escape(name) for name in sorted(CAR_MODEL_NAMES, key=len, reverse=True))
    + r")(?!\w)",
    flags=re.IGNORECASE,
)


def normalize_spaces(text: str) -> str:
    return SPACE_RE.sub(" ", text).strip()


def clean_text(raw_text: str) -> str:
    text = unicodedata.normalize("NFC", str(raw_text))
    text = CONTROL_RE.sub(" ", text)
    return normalize_spaces(text)


def normalize_car_model_names(text: str) -> str:
    return CAR_MODEL_RE.sub(CAR_MODEL_TOKEN, text)


def normalize_for_model(raw_text: str) -> str:
    return normalize_spaces(normalize_car_model_names(clean_text(raw_text)))
