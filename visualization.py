"""
visualization.py
----------------
All plotting functions for EDA, predictions, and model evaluation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import os

STYLE = "seaborn-v0_8-darkgrid"
PALETTE = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def _save(fig, filename: str):
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"📊 Saved → {path}")


def plot_raw_data(df: pd.DataFrame):
    """Plot raw sales trend with rolling average."""
    plt.style.use(STYLE)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["date"], df["sales"], alpha=0.5, color=PALETTE[0], label="Daily Sales")
    ax.plot(df["date"], df["sales"].rolling(30).mean(), color=PALETTE[1],
            linewidth=2, label="30-Day Moving Average")
    ax.set_title("Historical Sales Data", fontsize=16, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.xticks(rotation=45)
    ax.legend()
    _save(fig, "01_raw_data.png")


def plot_seasonality(df: pd.DataFrame):
    """Box plots for monthly and day-of-week seasonality."""
    plt.style.use(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
    day_names   = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

    df.boxplot(column="sales", by="month", ax=axes[0], patch_artist=True)
    axes[0].set_title("Sales by Month")
    axes[0].set_xticklabels(month_names)
    axes[0].set_xlabel("Month")
    axes[0].set_ylabel("Sales")

    df.boxplot(column="sales", by="day_of_week", ax=axes[1], patch_artist=True)
    axes[1].set_title("Sales by Day of Week")
    axes[1].set_xticklabels(day_names)
    axes[1].set_xlabel("Day")
    axes[1].set_ylabel("Sales")

    fig.suptitle("Seasonality Analysis", fontsize=14, fontweight="bold")
    _save(fig, "02_seasonality.png")


def plot_predictions(dates, y_true, predictions: dict, title: str = "Model Predictions"):
    """Overlay actual vs predicted for multiple models."""
    plt.style.use(STYLE)
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(dates, y_true, color="black", linewidth=1.5, label="Actual", zorder=5)

    for i, (name, y_pred) in enumerate(predictions.items()):
        length = min(len(dates), len(y_pred))
        ax.plot(dates[:length], y_pred[:length],
                color=PALETTE[i % len(PALETTE)], linewidth=1.5,
                linestyle="--", label=name, alpha=0.85)

    ax.set_title(title, fontsize=16, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45)
    ax.legend()
    _save(fig, "03_predictions.png")


def plot_residuals(y_true, y_pred, model_name: str = "Model"):
    """Residual plot and distribution."""
    plt.style.use(STYLE)
    residuals = np.array(y_true) - np.array(y_pred)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(y_pred, residuals, alpha=0.4, color=PALETTE[0])
    axes[0].axhline(0, color="red", linewidth=1.5, linestyle="--")
    axes[0].set_title(f"{model_name} — Residuals vs Fitted")
    axes[0].set_xlabel("Fitted Values")
    axes[0].set_ylabel("Residuals")

    axes[1].hist(residuals, bins=40, color=PALETTE[2], edgecolor="white")
    axes[1].set_title(f"{model_name} — Residual Distribution")
    axes[1].set_xlabel("Residual")
    axes[1].set_ylabel("Count")

    fig.suptitle(f"Residual Analysis — {model_name}", fontsize=14, fontweight="bold")
    _save(fig, f"04_residuals_{model_name.lower().replace(' ', '_')}.png")


def plot_model_comparison(comparison_df):
    """Bar chart comparing RMSE and R² across models."""
    plt.style.use(STYLE)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    comparison_df["RMSE"].plot(kind="bar", ax=axes[0], color=PALETTE[0], edgecolor="white")
    axes[0].set_title("RMSE (lower is better)", fontweight="bold")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=30)

    comparison_df["R²"].plot(kind="bar", ax=axes[1], color=PALETTE[2], edgecolor="white")
    axes[1].set_title("R² Score (higher is better)", fontweight="bold")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=30)

    fig.suptitle("Model Performance Comparison", fontsize=14, fontweight="bold")
    _save(fig, "05_model_comparison.png")


def plot_forecast(last_dates, history, forecast: np.ndarray, model_name: str = "ARIMA"):
    """Plot historical data + future forecast horizon."""
    plt.style.use(STYLE)
    fig, ax = plt.subplots(figsize=(14, 6))

    future_dates = pd.date_range(last_dates[-1], periods=len(forecast) + 1, freq="D")[1:]

    ax.plot(last_dates[-90:], history[-90:], color="black", linewidth=1.5, label="Historical")
    ax.plot(future_dates, forecast, color=PALETTE[1], linewidth=2,
            linestyle="--", label=f"{model_name} Forecast")

    ax.fill_between(future_dates,
                    forecast * 0.92,
                    forecast * 1.08,
                    color=PALETTE[1], alpha=0.15, label="~8% Confidence Band")

    ax.axvline(last_dates[-1], color="gray", linestyle=":", linewidth=1.5)
    ax.set_title(f"{model_name} — 30-Day Forecast", fontsize=16, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.xticks(rotation=45)
    ax.legend()
    _save(fig, "06_forecast.png")
