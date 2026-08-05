"""Data loading and preparation for churn prediction.

If no dataset is present, a realistic synthetic customer-churn dataset is
generated so the pipeline is fully runnable out of the box.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import RAW_DATA_PATH, TARGET_COLUMN, TEST_SIZE, RANDOM_STATE


def generate_synthetic_churn(n_samples: int = 5000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Create a realistic synthetic churn dataset.

    Churn probability is driven by tenure, monthly charges, contract type,
    and support calls so that models have genuine signal to learn.
    """
    rng = np.random.default_rng(seed)

    tenure_months = rng.integers(1, 72, n_samples)
    monthly_charges = rng.normal(70, 30, n_samples).clip(20, 150)
    total_charges = (tenure_months * monthly_charges * rng.uniform(0.9, 1.1, n_samples)).round(2)
    support_calls = rng.poisson(2, n_samples)
    contract_type = rng.choice(["month-to-month", "one-year", "two-year"], n_samples, p=[0.55, 0.25, 0.20])
    payment_method = rng.choice(["card", "bank-transfer", "electronic-check", "mailed-check"], n_samples)
    is_senior = rng.choice([0, 1], n_samples, p=[0.84, 0.16])

    # Build a churn score from real drivers, then convert to a probability.
    contract_risk = np.where(contract_type == "month-to-month", 1.2,
                     np.where(contract_type == "one-year", 0.3, -0.4))
    score = (
        -0.03 * tenure_months
        + 0.015 * monthly_charges
        + 0.35 * support_calls
        + contract_risk
        + 0.4 * is_senior
        + rng.normal(0, 0.5, n_samples)
    )
    churn_prob = 1 / (1 + np.exp(-(score - score.mean())))
    churn = (churn_prob > rng.uniform(0, 1, n_samples)).astype(int)

    return pd.DataFrame({
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges.round(2),
        "total_charges": total_charges,
        "support_calls": support_calls,
        "contract_type": contract_type,
        "payment_method": payment_method,
        "is_senior": is_senior,
        TARGET_COLUMN: churn,
    })


def load_data() -> pd.DataFrame:
    """Load the dataset from disk, or generate a synthetic one if missing."""
    if RAW_DATA_PATH.exists():
        return pd.read_csv(RAW_DATA_PATH)
    df = generate_synthetic_churn()
    RAW_DATA_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(RAW_DATA_PATH, index=False)
    return df


def split_data(df: pd.DataFrame):
    """Split into stratified train/test sets."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
