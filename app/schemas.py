from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = "ok"


class PredictionRequest(BaseModel):
    text: str = Field(..., description="Single text input for sentiment prediction.")


class PredictionResponse(BaseModel):
    text: str
    sentiment: Literal["negative", "neutral", "positive"]
    confidence: float = Field(..., ge=0.0, le=1.0)


class BatchPredictionRequest(BaseModel):
    texts: list[str] = Field(..., description="List of texts to classify.")