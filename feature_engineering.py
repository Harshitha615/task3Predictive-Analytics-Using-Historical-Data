"""
feature_engineering.py
-----------------------
Build time-series and regression features from the cleaned dataset.
"""

import numpy as np
import pandas as pd


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract calendar features from the date column."""
    df = df.copy()
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    df["quarter"] = df["date"].dt.quarter
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    return df


def add_rolling_features(df: pd.DataFrame, windows: list = [7, 14, 30]) -> pd.DataFrame:
    """Add rolling mean and std features for trend smoothing."""
    df = df.copy()
    for w in windows:
        df[f"rolling_mean_{w}"] = df["sales"].shift(1).rolling(w).mean()
        df[f"rolling_std_{w}"] = df["sales"].shift(1).rolling(w).std()
    return df


def add_fourier_features(df: pd.DataFrame, period: int = 365, n_terms: int = 3) -> pd.DataFrame:
    """Add Fourier terms to capture yearly seasonality."""
    df = df.copy()
    t = np.arange(len(df))
    for k in range(1, n_terms + 1):
        df[f"sin_{k}"] = np.sin(2 * np.pi * k * t / period)
        df[f"cos_{k}"] = np.cos(2 * np.pi * k * t / period)
    return df


def build_feature_matrix(df: pd.DataFrame, target: str = "sales") -> tuple:
    """Assemble feature matrix X and target vector y."""
    df = add_date_features(df)
    df = add_rolling_features(df)
    df = add_fourier_features(df)

    lag_cols = [c for c in df.columns if "lag" in c]
    roll_cols = [c for c in df.columns if "rolling" in c]
    fourier_cols = [c for c in df.columns if c.startswith(("sin_", "cos_"))]
    calendar_cols = ["month", "day_of_week", "week_of_year", "quarter", "is_weekend"]

    feature_cols = calendar_cols + lag_cols + roll_cols + fourier_cols
    feature_cols = [c for c in feature_cols if c in df.columns]

    df = df.dropna(subset=feature_cols).reset_index(drop=True)
    X = df[feature_cols]
    y = df[target]

    print(f"✅ Feature matrix: {X.shape[0]} samples × {X.shape[1]} features")
    return X, y, df
