# Customer Churn Prediction — End-to-End ML System

An end-to-end machine learning system that predicts customer churn, covering the full
lifecycle: data preparation, feature engineering, model training and tuning, evaluation,
and deployment as a containerized REST API.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0-green)
![FastAPI](https://img.shields.io/badge/FastAPI-0.104-teal)
![Docker](https://img.shields.io/badge/Docker-ready-blue)

## 🔗 Live Demo

**[▶ Try the interactive demo](https://saikarna60.github.io/churn-prediction/)**

Enter a customer profile and see the churn risk update in real time, with example
presets, feature importance, and the API request format.

![Churn Predictor demo](demo.png.png)

## Overview

This project compares several classifiers (Logistic Regression, Random Forest, and a
Optuna-tuned XGBoost) on a customer-churn task, selects the best model by ROC-AUC, and
serves it through a FastAPI endpoint. Class imbalance is handled with class weighting
and `scale_pos_weight`, and hyperparameters are tuned with cross-validated Optuna search.

## Architecture

```
Raw data ──> Feature engineering ──> Model training + Optuna tuning ──> Evaluation
                                                                            │
                                              Best model (joblib) <─────────┘
                                                     │
                                              FastAPI /predict ──> Docker container
```

## Tech Stack

- **ML:** scikit-learn, XGBoost, Optuna (hyperparameter tuning)
- **Serving:** FastAPI, Uvicorn, Pydantic
- **Packaging:** Docker
- **Testing:** pytest

## Project Structure

```
churn-prediction/
├── config.py           # Paths and hyperparameters
├── data.py             # Data loading + synthetic data generation
├── features.py         # scikit-learn preprocessing pipeline
├── train.py            # Training, Optuna tuning, model selection
├── app.py              # FastAPI serving app
├── test_pipeline.py    # Smoke tests
├── requirements.txt
├── Dockerfile
└── README.md
```

## Quickstart

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
python train.py
```

This generates a synthetic churn dataset (if none is present), trains and compares the
models, tunes XGBoost with Optuna, and saves the best model to `models/churn_model.joblib`.

### 3. Serve predictions

```bash
uvicorn app:app --reload
```

Open the interactive docs at **http://localhost:8000/docs**.

### Example request

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "tenure_months": 3,
    "monthly_charges": 95.0,
    "total_charges": 285.0,
    "support_calls": 5,
    "contract_type": "month-to-month",
    "payment_method": "electronic-check",
    "is_senior": 1
  }'
```

Response:

```json
{
  "churn": true,
  "churn_probability": 0.78,
  "risk_level": "high"
}
```

## Run with Docker

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

## Modeling Approach

| Step | Detail |
|------|--------|
| Feature engineering | Median/most-frequent imputation, standard scaling, one-hot encoding via `ColumnTransformer` |
| Models compared | Logistic Regression, Random Forest, XGBoost |
| Tuning | Optuna, 30 trials, 5-fold cross-validated ROC-AUC |
| Imbalance handling | `class_weight="balanced"` and `scale_pos_weight` |
| Selection metric | ROC-AUC on a held-out stratified test set |

## Testing

```bash
pytest test_pipeline.py
```

## License

MIT
