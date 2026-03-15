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
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Text must not be empty or only whitespace.")

        return cleaned

    def _transform(self, texts: list[str]):
        """Run all pipeline steps except the final classifier."""
        model = self._require_model()
        return model[:-1].transform(texts)

    def _classify(self, features) -> tuple:
        """Get labels and probabilities from the final classifier."""
        classifier = self._require_model()[-1]
        return classifier.predict(features), classifier.predict_proba(features)

    def predict(self, text: str) -> dict[str, Any]:
        """Predict sentiment for a single text."""
        cleaned_text = self._clean_text(text)

        features = self._transform([cleaned_text])
        labels, probabilities = self._classify(features)

        return {
            "text": cleaned_text,
            "sentiment": str(labels[0]),
            "confidence": round(float(probabilities[0].max()), 4),
        }

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """
        Predict sentiment for multiple texts in one model call.

        Transforms once through the TF-IDF stage and reuses the result
        for both prediction and probability extraction.
        """
        cleaned_texts = [self._clean_text(text) for text in texts]

        features = self._transform(cleaned_texts)
        labels, probability_rows = self._classify(features)

        return [
            {
                "text": text,
                "sentiment": str(label),
                "confidence": round(float(probs.max()), 4),
            }
            for text, label, probs in zip(cleaned_texts, labels, probability_rows)
        ]


sentiment_service = SentimentService()