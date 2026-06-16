"""
models.py
---------
Train Linear Regression, Random Forest, ARIMA, and LSTM models.
"""

import numpy as np
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.arima.model import ARIMA
import joblib
import os


# ── Regression Models ──────────────────────────────────────────────────────────

def train_linear_regression(X_train, y_train) -> LinearRegression:
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("✅ Linear Regression trained")
    return model


def train_random_forest(X_train, y_train, n_estimators: int = 100) -> RandomForestRegressor:
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    print(f"✅ Random Forest trained ({n_estimators} trees)")
    return model


# ── ARIMA Time-Series ──────────────────────────────────────────────────────────

def train_arima(series: np.ndarray, order: tuple = (5, 1, 0)):
    """Fit ARIMA on a 1-D time series array."""
    model = ARIMA(series, order=order)
    result = model.fit()
    print(f"✅ ARIMA{order} trained | AIC: {result.aic:.2f}")
    return result


def forecast_arima(arima_result, steps: int = 30) -> np.ndarray:
    forecast = arima_result.forecast(steps=steps)
    return np.array(forecast)


# ── LSTM Time-Series ───────────────────────────────────────────────────────────

def create_sequences(data: np.ndarray, window: int = 30):
    """Convert 1-D series into (X, y) sequence pairs for LSTM."""
    X, y = [], []
    for i in range(len(data) - window):
        X.append(data[i:i + window])
        y.append(data[i + window])
    return np.array(X), np.array(y)


def build_lstm(window: int = 30):
    """Build a simple LSTM model (requires TensorFlow)."""
    try:
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import LSTM, Dense, Dropout
        from tensorflow.keras.optimizers import Adam

        model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(window, 1)),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(1),
        ])
        model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")
        print("✅ LSTM model built")
        return model
    except ImportError:
        print("⚠️  TensorFlow not available — skipping LSTM")
        return None


def train_lstm(model, X_train: np.ndarray, y_train: np.ndarray,
               epochs: int = 20, batch_size: int = 32):
    if model is None:
        return None
    X_train = X_train.reshape((*X_train.shape, 1))
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.1,
        verbose=0,
    )
    print(f"✅ LSTM trained for {epochs} epochs")
    return history


def predict_lstm(model, X_test: np.ndarray) -> np.ndarray:
    if model is None:
        return np.array([])
    X_test = X_test.reshape((*X_test.shape, 1))
    return model.predict(X_test, verbose=0).flatten()


# ── Save / Load ────────────────────────────────────────────────────────────────

def save_model(model, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"💾 Model saved → {path}")


def load_model(path: str):
    model = joblib.load(path)
    print(f"📂 Model loaded ← {path}")
    return model
