# Sentiment Analysis API

A FastAPI service that predicts the sentiment of input text as `negative`, `neutral`, or `positive` and returns a confidence score.

## Project Structure

```text
sentiment-analysis-api/
├── app/
│   ├── __init__.py
│   ├── main.py
│   ├── model.py
│   └── schemas.py
├── model/
│   ├── model.joblib
│   ├── metrics.json
│   └── classification_report.txt
├── train.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Python Version

Python 3.10+

## Setup

### 1) Create and activate a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies

```bash
pip install -r requirements.txt
```

## Train the model

```bash
python train.py
```

This creates:

- `model/model.joblib`
- `model/metrics.json`
- `model/classification_report.txt`

## Run the API

```bash
uvicorn app.main:app --reload
```

The API will be available at:

- `http://127.0.0.1:8000`
- Interactive docs: `http://127.0.0.1:8000/docs`

## Endpoints

### Health Check

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{ "status": "ok" }
```

### Single Prediction

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"I absolutely love how fast the delivery was!\"}"
```

Example response:

```json
{
  "text": "I absolutely love how fast the delivery was!",
  "sentiment": "positive",
  "confidence": 0.9732
}
```

### Batch Prediction

```bash
curl -X POST "http://127.0.0.1:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d "{\"texts\": [\"Amazing support.\", \"This was disappointing.\", \"The package arrived today.\"]}"
```

Example response:

```json
[
  {
    "text": "Amazing support.",
    "sentiment": "positive",
    "confidence": 0.9871
  },
  {
    "text": "This was disappointing.",
    "sentiment": "negative",
    "confidence": 0.9614
  },
  {
    "text": "The package arrived today.",
    "sentiment": "neutral",
    "confidence": 0.8425
  }
]
```

## Approach

I chose a scikit-learn pipeline with TF-IDF features and Logistic Regression because it is fast, lightweight, explainable, and easy to deploy. I used the `cardiffnlp/tweet_eval` sentiment dataset because it already contains the three target labels needed for this API: negative, neutral, and positive. Keeping the vectorizer and classifier inside a single pipeline reduces serving mistakes because the same preprocessing used during training is reused during inference. With more time, I would tune hyperparameters on the validation split and evaluate the model on a customer-feedback-specific dataset to improve domain fit.

## Evaluation

The training script saves evaluation files to:

- `model/metrics.json`
- `model/classification_report.txt`

Before submission, copy the actual values from `model/metrics.json` here:

- Test Accuracy: `REPLACE_ME`
- Test Macro Precision: `REPLACE_ME`
- Test Macro Recall: `REPLACE_ME`
- Test Macro F1: `REPLACE_ME`

## Notes

- Confidence is the highest class probability returned by the classifier.
- The API returns HTTP 400 for invalid input such as empty text or an empty batch list.
- The model must be trained before starting the API.

## References

- FastAPI documentation: https://fastapi.tiangolo.com/
- scikit-learn documentation: https://scikit-learn.org/stable/
- Dataset card: https://huggingface.co/datasets/cardiffnlp/tweet_eval
