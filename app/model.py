from __future__ import annotations

from pathlib import Path
from typing import Any

from joblib import load
from sklearn.pipeline import Pipeline

MODEL_PATH = Path(__file__).resolve().parents[1] / "model" / "model.joblib"


class SentimentService:
    def __init__(self, model_path: Path = MODEL_PATH) -> None:
        self.model_path = model_path
        self.model: Pipeline | None = None

    def load(self) -> None:
        """Load the trained pipeline from disk."""
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at '{self.model_path}'. "
                "Run 'python train.py' before starting the API."
            )
        self.model = load(self.model_path)

    def _require_model(self) -> Pipeline:
        if self.model is None:
            raise RuntimeError("Model is not loaded.")
        return self.model

    @staticmethod
    def _clean_text(text: str) -> str:
        """Basic input validation and cleanup."""
        if not isinstance(text, str):
            raise ValueError("Text must be a string.")

        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Text must not be empty or only whitespace.")

        return cleaned

    def predict(self, text: str) -> dict[str, Any]:
        """Predict sentiment for a single text."""
        model = self._require_model()
        cleaned_text = self._clean_text(text)

        predicted_label = model.predict([cleaned_text])[0]
        probabilities = model.predict_proba([cleaned_text])[0]
        confidence = float(max(probabilities))

        return {
            "text": cleaned_text,
            "sentiment": str(predicted_label),
            "confidence": round(confidence, 4),
        }

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """
        Predict sentiment for multiple texts in one model call.

        This is better than calling the model once per text because it reduces overhead
        and is closer to how a real batch endpoint should behave.
        """
        model = self._require_model()
        cleaned_texts = [self._clean_text(text) for text in texts]

        predicted_labels = model.predict(cleaned_texts)
        probability_rows = model.predict_proba(cleaned_texts)

        results: list[dict[str, Any]] = []
        for text, label, probs in zip(cleaned_texts, predicted_labels, probability_rows):
            results.append(
                {
                    "text": text,
                    "sentiment": str(label),
                    "confidence": round(float(max(probs)), 4),
                }
            )

        return results


sentiment_service = SentimentService()