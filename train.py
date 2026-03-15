from __future__ import annotations

import json
import os
import re
from pathlib import Path

from datasets import load_dataset
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

# ---------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "model"
MODEL_PATH = MODEL_DIR / "model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
REPORT_PATH = MODEL_DIR / "classification_report.txt"

# ---------------------------------------------------------------------
# Dataset configuration
# ---------------------------------------------------------------------
DATASET_NAME = "Yelp/yelp_review_full"

# ---------------------------------------------------------------------
# Training configuration
# These values were finalized after comparing multiple models and
# testing various parameter combinations. This configuration gave
# the best performance for the current model.
# ---------------------------------------------------------------------
RANDOM_STATE = 42

TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 5
TFIDF_MAX_DF = 0.98
TFIDF_MAX_FEATURES = 60000
TFIDF_SUBLINEAR_TF = True
TFIDF_STRIP_ACCENTS = "unicode"

LOGREG_C = 3.0
LOGREG_SOLVER = "saga"
LOGREG_MAX_ITER = 2000
LOGREG_CLASS_WEIGHT = "balanced"


def configure_hf_env() -> None:
    """
    Configure Hugging Face download timeouts.

    This helps avoid timeouts on slower networks when the dataset
    is downloaded for the first time.
    """
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "180")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def map_yelp5_to3(label_5star: int) -> str:
    """
    Map Yelp 5-star labels into 3 sentiment classes.

    Original Yelp labels in Hugging Face:
    0 -> 1 star
    1 -> 2 stars
    2 -> 3 stars
    3 -> 4 stars
    4 -> 5 stars

    Final mapping for this API:
    0, 1 -> negative
    2    -> neutral
    3, 4 -> positive
    """
    if label_5star in (0, 1):
        return "negative"
    if label_5star == 2:
        return "neutral"
    return "positive"


def clean_text(text: str) -> str:
    """
    Lightweight text cleanup.

    - Normalize newlines and repeated whitespace.
    """
    text = str(text)
    text = text.replace("\n", " ").replace("\\n", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_data() -> tuple[list[str], list[str], list[str], list[str]]:
    """
    Load the official Yelp train and test splits.
    """
    configure_hf_env()
    dataset = load_dataset(DATASET_NAME)

    X_train = [clean_text(t) for t in dataset["train"]["text"]]
    y_train = [map_yelp5_to3(y) for y in dataset["train"]["label"]]

    X_test = [clean_text(t) for t in dataset["test"]["text"]]
    y_test = [map_yelp5_to3(y) for y in dataset["test"]["label"]]

    return X_train, y_train, X_test, y_test


def build_pipeline() -> Pipeline:
    """
    Build the final text classification pipeline.

    Why this model:
    - TF-IDF is a strong, lightweight baseline for text classification.
    - Word unigrams + bigrams help capture both single important words
      and short sentiment phrases like "not good".
    - Logistic Regression works well with sparse TF-IDF features.
    - class_weight='balanced' helps the model pay more attention to the
      harder / less dominant class after label remapping.
    """
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    strip_accents=TFIDF_STRIP_ACCENTS,
                    lowercase=True,
                    ngram_range=TFIDF_NGRAM_RANGE,
                    min_df=TFIDF_MIN_DF,
                    max_df=TFIDF_MAX_DF,
                    max_features=TFIDF_MAX_FEATURES,
                    sublinear_tf=TFIDF_SUBLINEAR_TF,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=LOGREG_C,
                    solver=LOGREG_SOLVER,
                    max_iter=LOGREG_MAX_ITER,
                    class_weight=LOGREG_CLASS_WEIGHT,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    X_train, y_train, X_test, y_test = load_data()

    print(f"Train size: {len(X_train)}")
    print(f"Test size: {len(X_test)}")

    print("\nTrain class distribution:")
    train_counts = {
        "negative": y_train.count("negative"),
        "neutral": y_train.count("neutral"),
        "positive": y_train.count("positive"),
    }
    print(json.dumps(train_counts, indent=2))

    print("\nTest class distribution:")
    test_counts = {
        "negative": y_test.count("negative"),
        "neutral": y_test.count("neutral"),
        "positive": y_test.count("positive"),
    }
    print(json.dumps(test_counts, indent=2))

    model = build_pipeline()

    print("\nTraining the model on the full training set...")
    model.fit(X_train, y_train)

    print("Evaluating on the official test set...")
    test_predictions = model.predict(X_test)

    test_accuracy = accuracy_score(y_test, test_predictions)

    report_text = classification_report(
        y_test,
        test_predictions,
        labels=["negative", "neutral", "positive"],
        digits=4,
        zero_division=0,
    )

    report_dict = classification_report(
        y_test,
        test_predictions,
        output_dict=True,
        zero_division=0,
    )

    metrics = {
        "dataset_name": DATASET_NAME,
        "label_mapping": {
            "0_1_stars": "negative",
            "3_stars": "neutral",
            "4_5_stars": "positive",
        },
        "train_size": len(X_train),
        "test_size": len(X_test),
        "tfidf_ngram_range": list(TFIDF_NGRAM_RANGE),
        "tfidf_min_df": TFIDF_MIN_DF,
        "tfidf_max_df": TFIDF_MAX_DF,
        "tfidf_max_features": TFIDF_MAX_FEATURES,
        "tfidf_sublinear_tf": TFIDF_SUBLINEAR_TF,
        "logreg_c": LOGREG_C,
        "logreg_solver": LOGREG_SOLVER,
        "logreg_max_iter": LOGREG_MAX_ITER,
        "logreg_class_weight": LOGREG_CLASS_WEIGHT,
        "random_state": RANDOM_STATE,
        "test_accuracy": round(float(test_accuracy), 4),
        "test_macro_precision": round(float(report_dict["macro avg"]["precision"]), 4),
        "test_macro_recall": round(float(report_dict["macro avg"]["recall"]), 4),
        "test_macro_f1": round(float(report_dict["macro avg"]["f1-score"]), 4),
        "test_weighted_precision": round(float(report_dict["weighted avg"]["precision"]), 4),
        "test_weighted_recall": round(float(report_dict["weighted avg"]["recall"]), 4),
        "test_weighted_f1": round(float(report_dict["weighted avg"]["f1-score"]), 4),
    }

    print("\nSaving model and reports...")
    dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")
    print(f"Saved classification report to: {REPORT_PATH}")

    print("\nMetrics summary:")
    print(json.dumps(metrics, indent=2))

    print("\nClassification report:")
    print(report_text)


if __name__ == "__main__":
    main()