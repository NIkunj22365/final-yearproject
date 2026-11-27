"""
StockVision AI — Time-Series Evaluation Metrics
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Calculates mathematically rigorous forecasting metrics:
- MAE (Mean Absolute Error)
- RMSE (Root Mean Squared Error)
- Safe MAPE (Mean Absolute Percentage Error with zero-division safeguard)
- sMAPE (Symmetric Mean Absolute Percentage Error)
- R-squared (Coefficient of Determination)
- Directional Accuracy (Hit rate on price movement sign)
"""

from __future__ import annotations

from typing import Dict, Optional
import numpy as np


def calculate_mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean Absolute Error."""
    return float(np.mean(np.abs(y_true - y_pred)))


def calculate_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def calculate_safe_mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """
    Safe Mean Absolute Percentage Error (MAPE).
    Avoids division by zero using denominator clamping with small epsilon.
    """
    denom = np.where(np.abs(y_true) < eps, eps, np.abs(y_true))
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def calculate_smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """
    Symmetric Mean Absolute Percentage Error (sMAPE).
    Bounded between 0% and 200%.
    """
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2.0
    denom = np.where(denom < eps, eps, denom)
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)


def calculate_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Coefficient of Determination (R^2).
    Returns 1 - SS_res / SS_tot. Can be negative for poor forecasts.
    """
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    if ss_tot == 0:
        return 0.0
    return float(1.0 - (ss_res / ss_tot))


def calculate_directional_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    origin_prices: Optional[np.ndarray] = None,
) -> float:
    """
    Directional Accuracy (Hit Rate).
    Measures percentage of correctly predicted price movement directions:
    sign(y_true - origin_price) == sign(y_pred - origin_price).
    """
    if origin_prices is None or len(origin_prices) != len(y_true):
        # Fallback to period-over-period direction if origin price not supplied
        if len(y_true) < 2:
            return 100.0
        true_diff = np.diff(y_true)
        pred_diff = np.diff(y_pred)
        matches = np.sign(true_diff) == np.sign(pred_diff)
        return float(np.mean(matches) * 100.0)

    true_direction = np.sign(y_true - origin_prices)
    pred_direction = np.sign(y_pred - origin_prices)
    matches = true_direction == pred_direction
    return float(np.mean(matches) * 100.0)


def evaluate_forecast(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    origin_prices: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Computes standard suite of evaluation metrics for a forecast series.
    """
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)

    # Filter any NaNs
    mask = np.isfinite(y_t) & np.isfinite(y_p)
    if not mask.any():
        return {
            "mae": float("nan"),
            "rmse": float("nan"),
            "safe_mape": float("nan"),
            "smape": float("nan"),
            "r2": float("nan"),
            "directional_accuracy": float("nan"),
            "sample_count": 0,
        }

    y_t_clean = y_t[mask]
    y_p_clean = y_p[mask]
    orig_clean = np.asarray(origin_prices, dtype=float)[mask] if origin_prices is not None else None

    return {
        "mae": round(calculate_mae(y_t_clean, y_p_clean), 3),
        "rmse": round(calculate_rmse(y_t_clean, y_p_clean), 3),
        "safe_mape": round(calculate_safe_mape(y_t_clean, y_p_clean), 2),
        "smape": round(calculate_smape(y_t_clean, y_p_clean), 2),
        "r2": round(calculate_r2(y_t_clean, y_p_clean), 4),
        "directional_accuracy": round(calculate_directional_accuracy(y_t_clean, y_p_clean, orig_clean), 2),
        "sample_count": int(np.sum(mask)),
    }
