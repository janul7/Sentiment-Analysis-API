from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from app.model import sentiment_service
from app.schemas import (
    BatchPredictionRequest,
    HealthResponse,
    PredictionRequest,
    PredictionResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load the model once when the API starts.

    This is cleaner than loading the model at import time because startup behavior
    stays explicit and the app fails fast if the model file is missing.
    """
    try:
        sentiment_service.load()
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Model file not found. Run 'python train.py' before starting the API."
        ) from exc

    yield


app = FastAPI(
    title="Sentiment Analysis API",
    description="Predict sentiment as negative, neutral, or positive.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["health"])
def health_check() -> HealthResponse:
    return HealthResponse(status="ok")


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(request: PredictionRequest) -> PredictionResponse:
    try:
        result = sentiment_service.predict(request.text)
        return PredictionResponse(**result)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/predict/batch", response_model=list[PredictionResponse], tags=["prediction"])
def predict_batch(request: BatchPredictionRequest) -> list[PredictionResponse]:
    # The assignment explicitly asks for a clear 400 on an empty list.
    if not request.texts:
        raise HTTPException(
            status_code=400,
            detail="`texts` must contain at least one item.",
        )

    try:
        results = sentiment_service.predict_batch(request.texts)
        return [PredictionResponse(**item) for item in results]
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc