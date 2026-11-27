"""
StockVision AI — Prediction Uncertainty via Conformal Prediction
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Constructs mathematically valid prediction intervals using Split Conformal Prediction
calibrated strictly on chronological out-of-sample validation data. Evaluates empirical
coverage and interval width on held-out test data.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.models.base import BaseForecastModel

logger = logging.getLogger(__name__)


@dataclass
class PredictionInterval:
    """Represents a conformal prediction interval with empirical calibration diagnostics."""
    point_forecast: float
    lower_bound: float
    upper_bound: float
    nominal_coverage: float  # e.g. 0.90
    interval_width: float
    empirical_test_coverage: Optional[float]  # Observed coverage % on test set
    calibration_samples: int
    calibration_period: str
    method: str
    limitations: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ConformalIntervalPredictor:
    """
    Split Conformal Prediction Engine for Time-Series Forecasting.
    Uses non-conformity scores (absolute forecast errors) from chronological validation data.
    """

    def __init__(
        self,
        model: BaseForecastModel,
        validation_df: pd.DataFrame,
        target_col: str,
        feature_cols: Optional[List[str]] = None,
    ) -> None:
        self.model = model
        self.target_col = target_col
        self.feature_cols = feature_cols or getattr(model, "feature_cols", [])
        
        # Prepare calibration split
        clean_cal = validation_df.dropna(subset=[target_col]).copy()
        if len(clean_cal) < 10:
            raise ValueError(f"Insufficient validation samples for calibration: {len(clean_cal)} rows")

        self.cal_samples_count = len(clean_cal)
        self.cal_start = str(clean_cal["Date"].iloc[0]) if "Date" in clean_cal.columns else "Val Start"
        self.cal_end = str(clean_cal["Date"].iloc[-1]) if "Date" in clean_cal.columns else "Val End"

        # Compute non-conformity scores on calibration data: e_i = |y_i - y_hat_i|
        y_true = clean_cal[target_col].values
        y_pred = model.predict(clean_cal)

        self.residuals = np.abs(y_true - y_pred)
        logger.info(
            "Calibrated conformal predictor on %d samples: median error ₹ %.2f, 90th percentile ₹ %.2f",
            self.cal_samples_count,
            float(np.median(self.residuals)),
            float(np.percentile(self.residuals, 90)),
        )

    def compute_conformal_quantile(self, nominal_coverage: float = 0.90) -> float:
        """
        Calculates the conformal quantile score at level 1 - alpha:
        q = Quantile(residuals, ceil((n + 1)(1 - alpha)) / n)
        """
        n = self.cal_samples_count
        alpha = 1.0 - nominal_coverage
        quantile_level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
        q = float(np.quantile(self.residuals, quantile_level))
        return q

    def predict_interval(
        self,
        feature_row: pd.DataFrame,
        nominal_coverage: float = 0.90,
        test_df: Optional[pd.DataFrame] = None,
    ) -> PredictionInterval:
        """
        Constructs a prediction interval for the input observation.
        Optionally evaluates empirical coverage on the held-out test split.
        """
        pred_arr = self.model.predict(feature_row)
        point_pred = float(pred_arr[0])

        q = self.compute_conformal_quantile(nominal_coverage=nominal_coverage)
        lower_bound = max(0.0, point_pred - q)
        upper_bound = point_pred + q
        width = upper_bound - lower_bound

        # Empirical test coverage evaluation if test data provided
        empirical_cov = None
        if test_df is not None and not test_df.empty and self.target_col in test_df.columns:
            clean_test = test_df.dropna(subset=[self.target_col]).copy()
            if len(clean_test) > 0:
                test_y = clean_test[self.target_col].values
                test_preds = self.model.predict(clean_test)
                test_lower = np.maximum(0.0, test_preds - q)
                test_upper = test_preds + q
                covered = (test_y >= test_lower) & (test_y <= test_upper)
                empirical_cov = round(float(np.mean(covered) * 100.0), 2)

        period_str = f"{self.cal_start} to {self.cal_end}"

        limitations = (
            "Conformal prediction intervals provide theoretical marginal coverage assuming "
            "exchangeability. Financial asset returns exhibit volatility clustering and non-stationarity, "
            "so empirical coverage during extreme market stress may diverge from nominal levels. "
            "This interval is NOT a guaranteed future price range."
        )

        return PredictionInterval(
            point_forecast=round(point_pred, 2),
            lower_bound=round(lower_bound, 2),
            upper_bound=round(upper_bound, 2),
            nominal_coverage=nominal_coverage,
            interval_width=round(width, 2),
            empirical_test_coverage=empirical_cov,
            calibration_samples=self.cal_samples_count,
            calibration_period=period_str,
            method="Split Conformal Prediction (Chronological Residual Calibration)",
            limitations=limitations,
        )
