"""
tests/test_pipeline.py
----------------------
Unit tests for preprocessing, features, models, and evaluation.
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import generate_sample_data, clean_data, add_lag_features, split_data
from src.feature_engineering import add_date_features, add_rolling_features, build_feature_matrix
from src.models import train_linear_regression, train_random_forest, train_arima, forecast_arima
from src.evaluation import compute_metrics, compare_models


# ── Data Preprocessing ────────────────────────────────────────────────────────

def test_generate_sample_data():
    df = generate_sample_data(n=100)
    assert len(df) == 100
    assert "sales" in df.columns
    assert "date" in df.columns
    assert df["sales"].isna().sum() == 0


def test_clean_data_removes_outliers():
    df = generate_sample_data(n=200)
    df.loc[0, "sales"] = 1e6  # inject outlier
    cleaned = clean_data(df)
    assert cleaned["sales"].max() < 1e6


def test_lag_features():
    df = generate_sample_data(n=100)
    df = add_lag_features(df, lags=[1, 7])
    assert "sales_lag_1" in df.columns
    assert "sales_lag_7" in df.columns
    assert df.isna().sum().sum() == 0


def test_split_data():
    df = generate_sample_data(n=200)
    train, test = split_data(df, test_ratio=0.2)
    assert len(train) + len(test) == 200
    assert train["date"].max() < test["date"].min()


# ── Feature Engineering ───────────────────────────────────────────────────────

def test_date_features():
    df = generate_sample_data(n=50)
    df = add_date_features(df)
    for col in ["year", "month", "day", "day_of_week", "quarter", "is_weekend"]:
        assert col in df.columns


def test_rolling_features():
    df = generate_sample_data(n=100)
    df = add_rolling_features(df, windows=[7])
    assert "rolling_mean_7" in df.columns
    assert "rolling_std_7" in df.columns


def test_build_feature_matrix():
    df = generate_sample_data(n=200)
    df = add_lag_features(df)
    X, y, _ = build_feature_matrix(df)
    assert X.shape[0] == y.shape[0]
    assert X.shape[1] > 0


# ── Models ────────────────────────────────────────────────────────────────────

def _get_xy():
    df = generate_sample_data(n=300)
    df = add_lag_features(df, lags=[1, 7])
    X, y, _ = build_feature_matrix(df)
    split = int(len(X) * 0.8)
    return X.iloc[:split], X.iloc[split:], y.iloc[:split], y.iloc[split:]


def test_linear_regression():
    X_tr, X_te, y_tr, y_te = _get_xy()
    model = train_linear_regression(X_tr, y_tr)
    preds = model.predict(X_te)
    assert len(preds) == len(y_te)


def test_random_forest():
    X_tr, X_te, y_tr, y_te = _get_xy()
    model = train_random_forest(X_tr, y_tr, n_estimators=10)
    preds = model.predict(X_te)
    assert len(preds) == len(y_te)


def test_arima():
    df = generate_sample_data(n=150)
    series = df["sales"].values
    result = train_arima(series[:120], order=(2, 1, 0))
    forecast = forecast_arima(result, steps=10)
    assert len(forecast) == 10


# ── Evaluation ────────────────────────────────────────────────────────────────

def test_compute_metrics():
    y_true = np.array([100, 110, 120, 130])
    y_pred = np.array([102, 108, 118, 132])
    m = compute_metrics(y_true, y_pred, "Test")
    assert m["MAE"] > 0
    assert m["RMSE"] > 0
    assert m["R²"] <= 1.0


def test_compare_models():
    results = [
        {"Model": "A", "MAE": 5.0, "RMSE": 7.0, "MAPE (%)": 3.0, "R²": 0.90},
        {"Model": "B", "MAE": 3.0, "RMSE": 4.5, "MAPE (%)": 2.0, "R²": 0.95},
    ]
    df = compare_models(results)
    assert df.index[0] == "B"   # B has lower RMSE, should rank first


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
