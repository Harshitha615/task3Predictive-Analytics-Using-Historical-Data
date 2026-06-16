"""
data_preprocessing.py
---------------------
Load, clean, and preprocess historical time-series data.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


def generate_sample_data(n: int = 500, seed: int = 42) -> pd.DataFrame:
    """Generate synthetic monthly sales data with trend, seasonality, and noise."""
    np.random.seed(seed)
    dates = pd.date_range(start="2019-01-01", periods=n, freq="D")
    t = np.arange(n)

    trend = 0.15 * t
    seasonality = 20 * np.sin(2 * np.pi * t / 365)
    noise = np.random.normal(0, 5, n)
    sales = 100 + trend + seasonality + noise

    df = pd.DataFrame({
        "date": dates,
        "sales": np.round(sales, 2),
        "day_of_week": dates.dayofweek,
        "month": dates.month,
        "quarter": dates.quarter,
    })
    return df


def load_data(filepath: str = None) -> pd.DataFrame:
    """Load CSV or generate sample data if no path provided."""
    if filepath:
        df = pd.read_csv(filepath, parse_dates=["date"])
        print(f"✅ Loaded {len(df)} rows from {filepath}")
    else:
        df = generate_sample_data()
        print(f"✅ Generated {len(df)} rows of synthetic sales data")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values, duplicates, and outliers."""
    original_len = len(df)

    # Drop duplicates
    df = df.drop_duplicates()

    # Forward-fill missing values for time series
    df = df.sort_values("date").reset_index(drop=True)
    df["sales"] = df["sales"].interpolate(method="linear")

    # Remove outliers using IQR
    Q1, Q3 = df["sales"].quantile(0.25), df["sales"].quantile(0.75)
    IQR = Q3 - Q1
    df = df[(df["sales"] >= Q1 - 1.5 * IQR) & (df["sales"] <= Q3 + 1.5 * IQR)]

    print(f"✅ Cleaned data: {original_len} → {len(df)} rows")
    return df.reset_index(drop=True)


def add_lag_features(df: pd.DataFrame, lags: list = [1, 7, 30]) -> pd.DataFrame:
    """Add lag features for time-series regression."""
    for lag in lags:
        df[f"sales_lag_{lag}"] = df["sales"].shift(lag)
    df = df.dropna().reset_index(drop=True)
    return df


def split_data(df: pd.DataFrame, test_ratio: float = 0.2):
    """Chronological train/test split (no shuffling for time series)."""
    split_idx = int(len(df) * (1 - test_ratio))
    train, test = df.iloc[:split_idx], df.iloc[split_idx:]
    print(f"✅ Train: {len(train)} rows | Test: {len(test)} rows")
    return train, test


def scale_data(train: pd.Series, test: pd.Series):
    """MinMax scale target variable; return scaler for inverse transform."""
    scaler = MinMaxScaler()
    train_scaled = scaler.fit_transform(train.values.reshape(-1, 1)).flatten()
    test_scaled = scaler.transform(test.values.reshape(-1, 1)).flatten()
    return train_scaled, test_scaled, scaler
