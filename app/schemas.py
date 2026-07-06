from __future__ import annotations

from pydantic import BaseModel, Field


class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        examples=["Toyota Vios đi phố khá êm, tiết kiệm xăng và dễ bảo dưỡng."],
    )


class PredictResponse(BaseModel):
    label: str
    confidence: float
    scores: dict[str, float]
    truncated: bool = False
