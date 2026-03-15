# Sentiment Analysis API

A FastAPI service that predicts the sentiment of input text as `negative`, `neutral`, or `positive` and returns a confidence score.

## Python Version

Python 3.12.0

## Setup

### 1) Create and activate a virtual environment

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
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

macOS/Linux:

```bash
curl http://127.0.0.1:8000/health
```

Windows PowerShell:

```powershell
curl.exe http://127.0.0.1:8000/health
```

Expected response:

```json
{ "status": "ok" }
```

### Single Prediction

macOS/Linux:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "I absolutely love how fast the delivery was!"}'
```

Windows PowerShell:

```powershell
curl.exe --% -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d "{\"text\":\"I absolutely love how fast the delivery was!\"}"
```

Example response:

```json
{
  "text": "I absolutely love how fast the delivery was!",
  "sentiment": "positive",
  "confidence": 0.803
}
```

### Batch Prediction

macOS/Linux:

```bash
curl -X POST http://127.0.0.1:8000/predict/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Amazing support.", "This was disappointing.", "The package arrived today."]}'
```

Windows PowerShell:

```powershell
curl.exe --% -X POST "http://127.0.0.1:8000/predict/batch" -H "Content-Type: application/json" -d "{\"texts\":[\"Amazing support.\",\"This was disappointing.\",\"The package arrived today.\"]}"
```

Example response:

```json
[
  {
    "text": "Amazing support.",
    "sentiment": "positive",
    "confidence": 0.9991
  },
  {
    "text": "This was disappointing.",
    "sentiment": "negative",
    "confidence": 0.9643
  },
  {
    "text": "The package arrived today.",
    "sentiment": "neutral",
    "confidence": 0.641
  }
]
```

## Approach

I built a sentiment classifier using a scikit-learn pipeline with TF-IDF features and Logistic Regression because it is lightweight, fast to train, interpretable, and easy to deploy in FastAPI. I first explored the TweetEval sentiment dataset, but its short and noisy tweet-style text was less suitable for this baseline model. I then used the Yelp Review Full dataset and mapped its 5-star labels into the required 3 sentiment classes: 1-2 as negative, 3 as neutral, and 4-5 as positive. I compared multiple TF-IDF and Logistic Regression variants and selected the best-performing configuration based on validation results. With more time, I would compare this baseline against a transformer-based model and evaluate it on a dataset closer to real customer feedback.

## Notes

- Confidence is the highest class probability returned by the classifier.
- The API returns HTTP 400 for invalid input such as empty text or an empty batch list.

### References

Yelp Review Full dataset card: https://huggingface.co/datasets/Yelp/yelp_review_full
