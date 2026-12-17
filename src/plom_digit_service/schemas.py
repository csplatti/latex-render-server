"""Pydantic schemas for the public API."""

from __future__ import annotations

from pydantic import BaseModel, Field


DIGIT_CLASSES = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "blank"]


class DigitRequest(BaseModel):
    """Single digit-crop prediction request."""

    crop_id: str = Field(min_length=1, max_length=200)
    paper_number: int = Field(ge=1)
    digit_position: int = Field(ge=1)
    image: str = Field(min_length=1)


class NDigitsRequest(BaseModel):
    """Multi digit-crop prediction request."""

    items: list[DigitRequest] = Field(min_length=1)


class ModelInfo(BaseModel):
    """Model metadata returned with every prediction."""

    name: str
    version: str
    filename: str
    revision: str
    sha256: str


class DigitResponse(BaseModel):
    """Single digit-crop prediction response."""

    crop_id: str
    paper_number: int
    digit_position: int
    prediction: str
    prediction_index: int = Field(ge=0, le=10)
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: list[float] = Field(min_length=11, max_length=11)
    classes: list[str] = Field(default_factory=lambda: DIGIT_CLASSES.copy())
    model: ModelInfo


class NDigitsResponse(BaseModel):
    """Multi digit-crop prediction response."""

    predictions: list[DigitResponse] = Field(min_length=1)
