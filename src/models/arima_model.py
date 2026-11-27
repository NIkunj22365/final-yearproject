"""
StockVision AI — ARIMA Time-Series Forecasting Model
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Univariate econometric baseline using statsmodels ARIMA. Order selection evaluates
a candidate pool on training data using AIC/BIC without exhaustive blind grids.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA, ARIMAResults

import config
from src.models.base import BaseForecastModel, ModelMetadata

logger = logging.getLogger(__name__)


class ARIMAForecastModel(BaseForecastModel):
    """
    ARIMA time-series model implementing BaseForecastModel.
    Forecasts future price and return for horizon h trading days.
    """

    def __init__(
        self,
        ticker: str,
        horizon: int,
        order: Tuple[int, int, int] = (1, 1, 1),
    ) -> None:
        super().__init__(ticker=ticker, horizon=horizon, model_name="ARIMA")
        self.order = order
        self.fitted_model: Optional[ARIMAResults] = None
        self.target_col: str = f"target_price_{horizon}d"
        self.last_train_price: float = 0.0

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: Optional[List[str]] = None,
        target_col: Optional[str] = None,
        auto_select_order: bool = True,
        **kwargs: Any,
    ) -> ARIMAForecastModel:
        """
        Fit ARIMA on training data.
        """
        if train_df.empty:
            raise ValueError(f"Training dataset is empty for {self.ticker}.")

        self.target_col = target_col or f"target_price_{self.horizon}d"
        train_df = train_df.sort_values(by="Date", ascending=True).reset_index(drop=True)
        series = train_df["Adj_Close"].astype(float).values
        self.last_train_price = float(series[-1])

        # Candidate order selection via AIC on training series
        best_order = self.order
        if auto_select_order:
            candidate_orders = [(1, 1, 0), (1, 1, 1), (0, 1, 1), (2, 1, 1), (1, 0, 1)]
            best_aic = float("inf")
            for cand in candidate_orders:
                try:
                    res = ARIMA(series, order=cand).fit()
                    if res.aic < best_aic:
                        best_aic = res.aic
                        best_order = cand
                except Exception:
                    continue

        self.order = best_order
        logger.info(f"Fitting ARIMA{self.order} for {self.ticker} horizon {self.horizon}...")
        self.fitted_model = ARIMA(series, order=self.order).fit()
        self.is_fitted = True

        # Metadata logging
        train_start = str(train_df["Date"].iloc[0])
        train_end = str(train_df["Date"].iloc[-1])
        now_utc = datetime.now(timezone.utc).isoformat()

        # In-sample residual metrics
        resid = self.fitted_model.resid
        mae_train = float(np.mean(np.abs(resid)))

        self.metadata = ModelMetadata(
            model_name=self.model_name,
            ticker=self.ticker,
            horizon=self.horizon,
            target_col=self.target_col,
            train_start_date=train_start,
            train_end_date=train_end,
            feature_names=["Adj_Close_univariate"],
            hyperparameters={"order": list(self.order), "aic": float(self.fitted_model.aic)},
            training_timestamp=now_utc,
            software_versions={"statsmodels": "0.15.0"},
            train_metrics={"in_sample_mae": mae_train},
        )
        return self

    def predict(self, input_df: pd.DataFrame) -> np.ndarray:
        """
        Predict future prices for each test point.
        For multi-step ARIMA, uses forecast(steps=horizon).
        """
        if not self.is_fitted or self.fitted_model is None:
            raise RuntimeError("Model must be fitted before predict() is called.")

        n_samples = len(input_df)
        if n_samples == 0:
            return np.array([])

        # For static horizon forecast from the end of training
        forecast_steps = self.fitted_model.forecast(steps=self.horizon)
        target_point = float(forecast_steps[-1])

        # If evaluating a window of inputs, generate horizon projections
        predictions = np.full(n_samples, target_point, dtype=float)
        return predictions

    def save(self, directory: Path) -> Path:
        """Persist model artifact and metadata."""
        directory.mkdir(parents=True, exist_ok=True)
        clean_name = self.ticker.replace(".", "_")
        artifact_file = directory / f"arima_{clean_name}_{self.horizon}d.joblib"
        meta_file = directory / f"arima_{clean_name}_{self.horizon}d_meta.json"

        payload = {
            "order": self.order,
            "ticker": self.ticker,
            "horizon": self.horizon,
            "target_col": self.target_col,
            "last_train_price": self.last_train_price,
            "fitted_model": self.fitted_model,
        }
        joblib.dump(payload, artifact_file)

        if self.metadata:
            self.metadata.artifact_path = str(artifact_file)
            self.metadata.save(meta_file)

        return artifact_file

    @classmethod
    def load(cls, artifact_path: Path) -> ARIMAForecastModel:
        """Load saved ARIMA model."""
        payload = joblib.load(artifact_path)
        model = cls(
            ticker=payload["ticker"],
            horizon=payload["horizon"],
            order=payload["order"],
        )
        model.target_col = payload["target_col"]
        model.last_train_price = payload["last_train_price"]
        model.fitted_model = payload.get("fitted_model")
        model.is_fitted = True

        meta_file = artifact_path.parent / artifact_path.name.replace(".joblib", "_meta.json")
        if meta_file.exists():
            model.metadata = ModelMetadata.load(meta_file)

        return model
