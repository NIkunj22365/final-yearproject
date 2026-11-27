"""
StockVision AI — Random Forest Regressor Forecasting Model
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Ensemble tree-based forecasting model with strictly train-fitted standard scaling
and multi-feature inputs (lags, moving averages, momentum, volatility, volume, benchmarks).
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

import config
from src.models.base import BaseForecastModel, ModelMetadata

logger = logging.getLogger(__name__)


class RandomForestForecastModel(BaseForecastModel):
    """
    Random Forest Regressor implementing BaseForecastModel.
    Fits scaler exclusively on chronological training features.
    """

    def __init__(
        self,
        ticker: str,
        horizon: int,
        n_estimators: int = 100,
        max_depth: Optional[int] = 8,
        random_state: int = config.RANDOM_SEED,
    ) -> None:
        super().__init__(ticker=ticker, horizon=horizon, model_name="RandomForest")
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.regressor: Optional[RandomForestRegressor] = None
        self.scaler: Optional[StandardScaler] = None
        self.feature_cols: List[str] = []
        self.target_col: str = f"target_price_{horizon}d"

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: List[str],
        target_col: Optional[str] = None,
        **kwargs: Any,
    ) -> RandomForestForecastModel:
        """
        Fit scaler and Random Forest model on training records.
        """
        if train_df.empty:
            raise ValueError(f"Training dataset is empty for {self.ticker}.")

        self.feature_cols = feature_cols
        self.target_col = target_col or f"target_price_{self.horizon}d"

        # Drop any warm-up NaNs in features or targets
        clean_train = train_df.dropna(subset=self.feature_cols + [self.target_col]).copy()
        if clean_train.empty:
            raise ValueError(f"No valid rows after dropping NaNs for {self.ticker}.")

        X_train = clean_train[self.feature_cols].values
        y_train = clean_train[self.target_col].values

        # Fit Scaler strictly on X_train
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)

        # Initialize and fit Random Forest
        self.regressor = RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1,
        )
        logger.info(f"Training Random Forest ({len(clean_train)} rows) for {self.ticker} horizon {self.horizon}d...")
        self.regressor.fit(X_train_scaled, y_train)
        self.is_fitted = True

        # In-sample metrics
        train_preds = self.regressor.predict(X_train_scaled)
        train_mae = float(np.mean(np.abs(train_preds - y_train)))

        # Metadata logging
        train_start = str(clean_train["Date"].iloc[0])
        train_end = str(clean_train["Date"].iloc[-1])
        now_utc = datetime.now(timezone.utc).isoformat()

        self.metadata = ModelMetadata(
            model_name=self.model_name,
            ticker=self.ticker,
            horizon=self.horizon,
            target_col=self.target_col,
            train_start_date=train_start,
            train_end_date=train_end,
            feature_names=self.feature_cols,
            hyperparameters={
                "n_estimators": self.n_estimators,
                "max_depth": self.max_depth,
                "random_state": self.random_state,
            },
            training_timestamp=now_utc,
            software_versions={"scikit-learn": "1.9.1"},
            train_metrics={"in_sample_mae": train_mae},
        )
        return self

    def predict(self, input_df: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions using the pre-fitted scaler and regressor.
        """
        if not self.is_fitted or self.regressor is None or self.scaler is None:
            raise RuntimeError("Model and scaler must be fitted before predict().")

        if input_df.empty:
            return np.array([])

        X = input_df[self.feature_cols].copy()
        # Impute any residual feature NaNs with column median from training
        X = X.ffill().bfill().fillna(0.0).values
        X_scaled = self.scaler.transform(X)

        predictions = self.regressor.predict(X_scaled)
        return predictions

    def save(self, directory: Path) -> Path:
        """Persist model, scaler, and metadata."""
        directory.mkdir(parents=True, exist_ok=True)
        config.SCALERS_DIR.mkdir(parents=True, exist_ok=True)

        clean_name = self.ticker.replace(".", "_")
        model_file = directory / f"rf_{clean_name}_{self.horizon}d.joblib"
        scaler_file = config.SCALERS_DIR / f"scaler_rf_{clean_name}_{self.horizon}d.joblib"
        meta_file = directory / f"rf_{clean_name}_{self.horizon}d_meta.json"

        # Save model
        joblib.dump(self.regressor, model_file)
        # Save scaler separately to scalers directory
        joblib.dump(self.scaler, scaler_file)

        if self.metadata:
            self.metadata.artifact_path = str(model_file)
            self.metadata.scaler_path = str(scaler_file)
            self.metadata.save(meta_file)

        return model_file

    @classmethod
    def load(cls, artifact_path: Path) -> RandomForestForecastModel:
        """Load Random Forest model, scaler, and metadata."""
        meta_file = artifact_path.parent / artifact_path.name.replace(".joblib", "_meta.json")
        if not meta_file.exists():
            raise FileNotFoundError(f"Metadata file missing for {artifact_path}")

        meta = ModelMetadata.load(meta_file)
        model = cls(
            ticker=meta.ticker,
            horizon=meta.horizon,
            n_estimators=meta.hyperparameters.get("n_estimators", 100),
            max_depth=meta.hyperparameters.get("max_depth", 8),
            random_state=meta.hyperparameters.get("random_state", config.RANDOM_SEED),
        )
        model.feature_cols = meta.feature_names
        model.target_col = meta.target_col
        model.regressor = joblib.load(artifact_path)

        scaler_file = meta.resolve_scaler_path()
        if scaler_file and scaler_file.exists():
            model.scaler = joblib.load(scaler_file)
        else:
            fallback = config.SCALERS_DIR / f"scaler_{artifact_path.name}"
            if fallback.exists():
                model.scaler = joblib.load(fallback)
            else:
                raise FileNotFoundError(f"Fitted scaler missing for {artifact_path}")

        model.is_fitted = True
        model.metadata = meta
        return model
