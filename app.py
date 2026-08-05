"""FastAPI service that serves churn predictions from the trained model.

Run:  uvicorn app:app --reload  (from the src/ directory)
Docs: http://localhost:8000/docs
"""
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from config import MODEL_PATH

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts the probability that a customer will churn.",
    version="1.0.0",
)

# Load the model once at startup.
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    model = None


class Customer(BaseModel):
    """Input schema for a single customer."""
    tenure_months: int = Field(..., ge=0, example=12)
    monthly_charges: float = Field(..., ge=0, example=79.99)
    total_charges: float = Field(..., ge=0, example=959.88)
    support_calls: int = Field(..., ge=0, example=3)
    contract_type: str = Field(..., example="month-to-month")
    payment_method: str = Field(..., example="electronic-check")
    is_senior: int = Field(..., ge=0, le=1, example=0)


class Prediction(BaseModel):
    churn: bool
    churn_probability: float
    risk_level: str


@app.get("/")
def root():
    return {"status": "ok", "service": "churn-prediction", "model_loaded": model is not None}


@app.get("/health")
def health():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")
    return {"status": "healthy"}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run train.py first.")

    df = pd.DataFrame([customer.model_dump()])
    proba = float(model.predict_proba(df)[0, 1])
    risk = "high" if proba >= 0.66 else "medium" if proba >= 0.33 else "low"

    return Prediction(
        churn=proba >= 0.5,
        churn_probability=round(proba, 4),
        risk_level=risk,
    )
