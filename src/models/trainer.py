"""
StockVision AI — Baseline Models Training Coordinator
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Coordinates training and persistence of ARIMA, Random Forest, and XGBoost models
across configured equities and forecast horizons (1, 5, 20 trading days).
Enforces strictly chronological train splits and train-only scaler fitting.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd

import config
from src.models.arima_model import ARIMAForecastModel
from src.models.random_forest_model import RandomForestForecastModel
from src.models.xgboost_model import XGBoostForecastModel
from src.models.recurrent_models import LSTMForecastModel, GRUForecastModel

logger = logging.getLogger(__name__)

# Standard feature columns used for multi-variable regression models
DEFAULT_FEATURE_COLUMNS = [
    "return_1d", "return_2d", "return_5d", "return_10d", "return_20d",
    "return_lag_1", "return_lag_2", "return_lag_5", "return_lag_10", "return_lag_20",
    "rolling_std_5", "rolling_std_20",
    "SMA_20", "SMA_50", "SMA_200",
    "EMA_12", "EMA_20", "EMA_26", "EMA_50",
    "RSI_14",
    "MACD_line", "MACD_signal", "MACD_hist",
    "BB_upper_20", "BB_middle_20", "BB_lower_20", "BB_bandwidth_20",
    "ATR_14",
    "volume_change", "volume_SMA_20", "volume_std_20",
    "benchmark_nifty_return", "benchmark_sensex_return", "benchmark_vix_change",
]


class BaselineModelTrainer:
    """Trains and serializes baseline forecasting models."""

    def __init__(
        self,
        models_dir: Path = config.MODELS_DIR,
        scalers_dir: Path = config.SCALERS_DIR,
        train_ratio: float = 0.70,
    ) -> None:
        self.models_dir = models_dir
        self.scalers_dir = scalers_dir
        self.train_ratio = train_ratio
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.scalers_dir.mkdir(parents=True, exist_ok=True)

    def train_ticker_horizon(
        self,
        ticker: str,
        horizon: int,
        feature_df: pd.DataFrame,
    ) -> Dict[str, Dict]:
        """
        Train ARIMA, Random Forest, and XGBoost for a given ticker and horizon.
        """
        target_col = f"target_price_{horizon}d"
        results: Dict[str, Dict] = {}

        # Sort chronologically and drop warm-up NaNs in target
        df = feature_df.sort_values(by="Date", ascending=True).reset_index(drop=True)
        # Drop rows missing target (the trailing horizon rows)
        valid_df = df.dropna(subset=[target_col]).copy()
        if len(valid_df) < 250:
            logger.warning(f"Insufficient rows ({len(valid_df)}) for {ticker} horizon {horizon}d.")
            return results

        # Chronological Split (No Shuffling!)
        split_idx = int(len(valid_df) * self.train_ratio)
        train_df = valid_df.iloc[:split_idx].copy()
        val_df = valid_df.iloc[split_idx:].copy()

        # Available feature columns present in dataframe
        avail_features = [col for col in DEFAULT_FEATURE_COLUMNS if col in train_df.columns]

        # 1. Train ARIMA
        try:
            arima = ARIMAForecastModel(ticker=ticker, horizon=horizon)
            arima.fit(train_df=train_df, target_col=target_col, auto_select_order=True)
            art_path = arima.save(self.models_dir)
            results["ARIMA"] = {
                "status": "SUCCESS",
                "artifact": str(art_path),
                "order": list(arima.order),
                "metadata": arima.get_metadata().to_dict() if arima.get_metadata() else {},
            }
        except Exception as e:
            logger.error(f"Failed training ARIMA for {ticker} {horizon}d: {e}")
            results["ARIMA"] = {"status": "FAILED", "error": str(e)}

        # 2. Train Random Forest
        try:
            rf = RandomForestForecastModel(ticker=ticker, horizon=horizon)
            rf.fit(train_df=train_df, feature_cols=avail_features, target_col=target_col)
            art_path = rf.save(self.models_dir)
            results["RandomForest"] = {
                "status": "SUCCESS",
                "artifact": str(art_path),
                "metadata": rf.get_metadata().to_dict() if rf.get_metadata() else {},
            }
        except Exception as e:
            logger.error(f"Failed training Random Forest for {ticker} {horizon}d: {e}")
            results["RandomForest"] = {"status": "FAILED", "error": str(e)}

        # 3. Train XGBoost
        try:
            xgb = XGBoostForecastModel(ticker=ticker, horizon=horizon)
            xgb.fit(train_df=train_df, feature_cols=avail_features, target_col=target_col)
            art_path = xgb.save(self.models_dir)
            results["XGBoost"] = {
                "status": "SUCCESS",
                "artifact": str(art_path),
                "metadata": xgb.get_metadata().to_dict() if xgb.get_metadata() else {},
            }
        except Exception as e:
            logger.error(f"Failed training XGBoost for {ticker} {horizon}d: {e}")
            results["XGBoost"] = {"status": "FAILED", "error": str(e)}

        return results

    def train_all(
        self,
        tickers: Optional[List[str]] = None,
        horizons: Optional[List[int]] = None,
    ) -> Dict[str, Dict]:
        """
        Train all models across all available tickers and horizons.
        """
        tickers = tickers or list(config.DEFAULT_EQUITIES.keys())
        horizons = horizons or config.FORECAST_HORIZONS

        registry: Dict[str, Dict] = {}
        now_str = datetime.now(timezone.utc).isoformat()

        for ticker in tickers:
            clean_name = ticker.replace(".", "_")
            feat_file = config.PROCESSED_DATA_DIR / f"{clean_name}_features.csv"
            if not feat_file.exists():
                logger.warning(f"Feature table not found for {ticker}, skipping.")
                continue

            feature_df = pd.read_csv(feat_file)
            registry[ticker] = {}

            for h in horizons:
                res = self.train_ticker_horizon(ticker=ticker, horizon=h, feature_df=feature_df)
                registry[ticker][f"{h}d"] = res

        # Persist registry
        reg_file = self.models_dir / "training_registry.json"
        with open(reg_file, "w", encoding="utf-8") as f:
            json.dump({"updated_at": now_str, "models": registry}, f, indent=2)

        return registry


    def train_recurrent_ticker_horizon(
        self,
        ticker: str,
        horizon: int,
        feature_df: pd.DataFrame,
    ) -> Dict[str, Dict]:
        """Train LSTM and GRU for a given ticker and horizon with train/val chronological split."""
        target_col = f"target_price_{horizon}d"
        results: Dict[str, Dict] = {}

        df = feature_df.sort_values(by="Date", ascending=True).reset_index(drop=True)
        valid_df = df.dropna(subset=[target_col]).copy()
        if len(valid_df) < 250:
            logger.warning(f"Insufficient rows ({len(valid_df)}) for {ticker} recurrent models.")
            return results

        # 70% Train, 15% Validation (Remaining 15% kept untouched for Phase F testing)
        n = len(valid_df)
        train_end = int(n * 0.70)
        val_end = int(n * 0.85)

        train_df = valid_df.iloc[:train_end].copy()
        val_df = valid_df.iloc[train_end:val_end].copy()

        avail_features = [col for col in DEFAULT_FEATURE_COLUMNS if col in train_df.columns]

        # 1. Train LSTM
        try:
            lstm = LSTMForecastModel(ticker=ticker, horizon=horizon, epochs=12, batch_size=32)
            lstm.fit(train_df=train_df, feature_cols=avail_features, target_col=target_col, val_df=val_df)
            art_path = lstm.save(self.models_dir)
            results["LSTM"] = {
                "status": "SUCCESS",
                "artifact": str(art_path),
                "metadata": lstm.get_metadata().to_dict() if lstm.get_metadata() else {},
            }
        except Exception as e:
            logger.error(f"Failed training LSTM for {ticker} {horizon}d: {e}")
            results["LSTM"] = {"status": "FAILED", "error": str(e)}

        # 2. Train GRU
        try:
            gru = GRUForecastModel(ticker=ticker, horizon=horizon, epochs=12, batch_size=32)
            gru.fit(train_df=train_df, feature_cols=avail_features, target_col=target_col, val_df=val_df)
            art_path = gru.save(self.models_dir)
            results["GRU"] = {
                "status": "SUCCESS",
                "artifact": str(art_path),
                "metadata": gru.get_metadata().to_dict() if gru.get_metadata() else {},
            }
        except Exception as e:
            logger.error(f"Failed training GRU for {ticker} {horizon}d: {e}")
            results["GRU"] = {"status": "FAILED", "error": str(e)}

        return results

    def train_all_recurrent(
        self,
        tickers: Optional[List[str]] = None,
        horizons: Optional[List[int]] = None,
    ) -> Dict[str, Dict]:
        """Train LSTM and GRU across tickers and horizons."""
        tickers = tickers or list(config.DEFAULT_EQUITIES.keys())
        horizons = horizons or config.FORECAST_HORIZONS

        reg_file = self.models_dir / "training_registry.json"
        registry = {}
        if reg_file.exists():
            with open(reg_file, "r", encoding="utf-8") as f:
                registry = json.load(f).get("models", {})

        now_str = datetime.now(timezone.utc).isoformat()

        for ticker in tickers:
            clean_name = ticker.replace(".", "_")
            feat_file = config.PROCESSED_DATA_DIR / f"{clean_name}_features.csv"
            if not feat_file.exists():
                continue

            feature_df = pd.read_csv(feat_file)
            if ticker not in registry:
                registry[ticker] = {}

            for h in horizons:
                h_key = f"{h}d"
                if h_key not in registry[ticker]:
                    registry[ticker][h_key] = {}
                rec_res = self.train_recurrent_ticker_horizon(ticker=ticker, horizon=h, feature_df=feature_df)
                registry[ticker][h_key].update(rec_res)

        with open(reg_file, "w", encoding="utf-8") as f:
            json.dump({"updated_at": now_str, "models": registry}, f, indent=2)

        return registry


def train_baseline_models() -> Dict[str, Dict]:
    trainer = BaselineModelTrainer()
    return trainer.train_all()


def train_all_models() -> Dict[str, Dict]:
    trainer = BaselineModelTrainer()
    trainer.train_all()
    return trainer.train_all_recurrent()
