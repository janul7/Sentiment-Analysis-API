from __future__ import annotations

import json
from pathlib import Path

from datasets import load_dataset
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

# Project paths
ROOT_DIR = Path(__file__).resolve().parent
MODEL_DIR = ROOT_DIR / "model"
MODEL_PATH = MODEL_DIR / "model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
REPORT_PATH = MODEL_DIR / "classification_report.txt"

# Dataset configuration
DATASET_NAME = "cardiffnlp/tweet_eval"
DATASET_CONFIG = "sentiment"

# Label mapping for the TweetEval sentiment subset
LABEL_MAP = {
    0: "negative",
    1: "neutral",
    2: "positive",
}

# Final hyperparameters chosen from GridSearchCV in the notebook
TFIDF_NGRAM_RANGE = (1, 1)
TFIDF_MIN_DF = 2
TFIDF_MAX_FEATURES = 30000
LOGREG_C = 2.0


def convert_labels(label_ids: list[int]) -> list[str]:
    """Convert dataset label IDs to human-readable class names."""
    return [LABEL_MAP[int(label)] for label in label_ids]


def load_data() -> tuple[list[str], list[str], list[str], list[str], list[str], list[str]]:
    """
    Load dataset splits.

    We use the TweetEval sentiment subset because it already provides
    the exact 3 labels needed by the API: negative, neutral, positive.
    """
    dataset = load_dataset(DATASET_NAME, DATASET_CONFIG)

    X_train = list(dataset["train"]["text"])
    y_train = convert_labels(list(dataset["train"]["label"]))

    X_val = list(dataset["validation"]["text"])
    y_val = convert_labels(list(dataset["validation"]["label"]))

    X_test = list(dataset["test"]["text"])
    y_test = convert_labels(list(dataset["test"]["label"]))

    return X_train, y_train, X_val, y_val, X_test, y_test


def build_pipeline() -> Pipeline:
    """
    Build the final text classification pipeline.

    Why this setup:
    - TF-IDF is a strong and lightweight baseline for text classification.
    - Unigrams performed best in notebook tuning for this dataset.
    - Logistic Regression works well with sparse TF-IDF features.
    - Keeping both steps in one Pipeline ensures training and inference use
      the exact same preprocessing.
    """
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=TFIDF_NGRAM_RANGE,
                    min_df=TFIDF_MIN_DF,
                    max_features=TFIDF_MAX_FEATURES,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=LOGREG_C,
                    max_iter=1000,
                ),
            ),
        ]
    )


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading dataset...")
    X_train, y_train, X_val, y_val, X_test, y_test = load_data()

    print(f"Train size: {len(X_train)}")
    print(f"Validation size: {len(X_val)}")
    print(f"Test size: {len(X_test)}")

    # Since hyperparameters were selected during notebook experimentation
    # using the validation split, we now refit the final model on
    # train + validation before evaluating once on the test split.
    X_train_full = X_train + X_val
    y_train_full = y_train + y_val

    print(f"Final training size (train + validation): {len(X_train_full)}")

    model = build_pipeline()

    print("Training final model...")
    model.fit(X_train_full, y_train_full)

    print("Evaluating on the test split...")
    test_predictions = model.predict(X_test)

    test_accuracy = accuracy_score(y_test, test_predictions)

    report_text = classification_report(
        y_test,
        test_predictions,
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
        "dataset_config": DATASET_CONFIG,
        "train_size": len(X_train),
        "validation_size": len(X_val),
        "final_train_size": len(X_train_full),
        "test_size": len(X_test),
        "tfidf_ngram_range": TFIDF_NGRAM_RANGE,
        "tfidf_min_df": TFIDF_MIN_DF,
        "tfidf_max_features": TFIDF_MAX_FEATURES,
        "logreg_c": LOGREG_C,
        "test_accuracy": round(float(test_accuracy), 4),
        "test_macro_precision": round(float(report_dict["macro avg"]["precision"]), 4),
        "test_macro_recall": round(float(report_dict["macro avg"]["recall"]), 4),
        "test_macro_f1": round(float(report_dict["macro avg"]["f1-score"]), 4),
    }

    print("Saving model and reports...")
    dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    REPORT_PATH.write_text(report_text, encoding="utf-8")

    print(f"Saved model to: {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")
    print(f"Saved classification report to: {REPORT_PATH}")
    print("\nMetrics summary:")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()