"""Smoke tests for the churn pipeline. Run with:  pytest"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from data import generate_synthetic_churn, split_data
from features import build_preprocessor


def test_synthetic_data_has_expected_columns():
    df = generate_synthetic_churn(n_samples=100)
    assert "churn" in df.columns
    assert len(df) == 100
    assert df["churn"].isin([0, 1]).all()


def test_split_shapes():
    df = generate_synthetic_churn(n_samples=200)
    X_train, X_test, y_train, y_test = split_data(df)
    assert len(X_train) + len(X_test) == 200
    assert len(y_train) == len(X_train)


def test_preprocessor_fits_and_transforms():
    df = generate_synthetic_churn(n_samples=200)
    X_train, X_test, y_train, y_test = split_data(df)
    prep = build_preprocessor()
    transformed = prep.fit_transform(X_train)
    assert transformed.shape[0] == len(X_train)
