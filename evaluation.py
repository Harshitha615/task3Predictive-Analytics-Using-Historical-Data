"""
evaluation.py
-------------
Compute and compare model performance metrics.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, model_name: str = "") -> dict:
    """Return MAE, RMSE, MAPE, and R² for a prediction."""
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-8, None))) * 100

    metrics = {"Model": model_name, "MAE": mae, "RMSE": rmse, "MAPE (%)": mape, "R²": r2}
    return metrics


def compare_models(results: list[dict]) -> pd.DataFrame:
    """Return a sorted comparison DataFrame from a list of metric dicts."""
    df = pd.DataFrame(results).set_index("Model")
    df = df.sort_values("RMSE")
    print("\n📊 Model Comparison:")
    print(df.round(4).to_string())
    return df


def residual_analysis(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Basic residual diagnostics."""
    residuals = np.array(y_true) - np.array(y_pred)
    return {
        "mean_residual": residuals.mean(),
        "std_residual": residuals.std(),
        "max_error": np.abs(residuals).max(),
        "residuals": residuals,
    }
