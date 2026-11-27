"""
StockVision AI — Time-Series Evaluation, Walk-Forward Validation & Model Selection
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Enforces strict time-series evaluation protocol:
1. Chronological date splits (70% Train, 15% Validation, 15% Final Test).
2. Rolling-origin walk-forward validation folds.
3. Model selection based STRICTLY on validation metrics (lowest MAE).
4. Untouched final test set evaluation.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

import config
from src.models.arima_model import ARIMAForecastModel
from src.models.metrics import evaluate_forecast
from src.models.random_forest_model import RandomForestForecastModel
from src.models.recurrent_models import GRUForecastModel, LSTMForecastModel
from src.models.trainer import DEFAULT_FEATURE_COLUMNS
from src.models.xgboost_model import XGBoostForecastModel

logger = logging.getLogger(__name__)


@dataclass
class SplitBoundaries:
    train_start: str
    train_end: str
    val_start: str
    val_end: str
    test_start: str
    test_end: str
    train_samples: int
    val_samples: int
    test_samples: int


@dataclass
class ModelPerformance:
    model_name: str
    ticker: str
    horizon: int
    validation_metrics: Dict[str, float]
    test_metrics: Dict[str, float]
    is_selected_best: bool = False
    selection_reason: Optional[str] = None


class TimeSeriesSplitter:
    """Partitions time series chronologically with zero overlap."""

    def __init__(
        self,
        train_ratio: float = 0.70,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    ) -> None:
        assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio

    def split(
        self_or_cls,
        df: Optional[pd.DataFrame] = None,
        target_col: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitBoundaries]:
        """Chronologically split clean DataFrame into train, validation, and test sets."""
        if isinstance(self_or_cls, TimeSeriesSplitter):
            actual_self = self_or_cls
            actual_df = df
            actual_target_col = target_col
        else:
            # Called directly on the class: TimeSeriesSplitter.split(...)
            actual_self = TimeSeriesSplitter()
            actual_df = self_or_cls
            actual_target_col = df if isinstance(df, str) else target_col

        if actual_df is None:
            raise ValueError("DataFrame 'df' is required for splitting.")

        train_ratio = actual_self.train_ratio
        val_ratio = actual_self.val_ratio

        if actual_target_col and actual_target_col in actual_df.columns:
            clean_df = actual_df.dropna(subset=[actual_target_col]).sort_values(by="Date", ascending=True).reset_index(drop=True)
        elif "target_price_1d" in actual_df.columns:
            clean_df = actual_df.dropna(subset=["target_price_1d"]).sort_values(by="Date", ascending=True).reset_index(drop=True)
        elif "Adj_Close" in actual_df.columns:
            clean_df = actual_df.dropna(subset=["Adj_Close"]).sort_values(by="Date", ascending=True).reset_index(drop=True)
        else:
            clean_df = actual_df.dropna().sort_values(by="Date" if "Date" in actual_df.columns else actual_df.columns[0], ascending=True).reset_index(drop=True)

        n = len(clean_df)
        if n < 100:
            raise ValueError(f"Insufficient samples ({n}) for 3-way time-series split.")

        train_end_idx = int(n * train_ratio)
        val_end_idx = int(n * (train_ratio + val_ratio))

        train_df = clean_df.iloc[:train_end_idx].copy().reset_index(drop=True)
        val_df = clean_df.iloc[train_end_idx:val_end_idx].copy().reset_index(drop=True)
        test_df = clean_df.iloc[val_end_idx:].copy().reset_index(drop=True)

        boundaries = SplitBoundaries(
            train_start=str(train_df["Date"].iloc[0]),
            train_end=str(train_df["Date"].iloc[-1]),
            val_start=str(val_df["Date"].iloc[0]),
            val_end=str(val_df["Date"].iloc[-1]),
            test_start=str(test_df["Date"].iloc[0]),
            test_end=str(test_df["Date"].iloc[-1]),
            train_samples=len(train_df),
            val_samples=len(val_df),
            test_samples=len(test_df),
        )
        return train_df, val_df, test_df, boundaries


class WalkForwardValidator:
    """Generates rolling-origin walk-forward validation folds."""

    def __init__(self, n_splits: int = 3, min_train_ratio: float = 0.50) -> None:
        self.n_splits = n_splits
        self.min_train_ratio = min_train_ratio

    def generate_folds(
        self, df: pd.DataFrame, target_col: str
    ) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """
        Generates expanding-window training and out-of-sample validation folds.
        Each fold trains only on observations prior to its validation window.
        """
        clean_df = df.dropna(subset=[target_col]).sort_values(by="Date", ascending=True).reset_index(drop=True)
        n = len(clean_df)
        min_train = int(n * self.min_train_ratio)
        eval_range = n - min_train
        step_size = eval_range // self.n_splits

        folds = []
        for i in range(self.n_splits):
            train_end = min_train + (i * step_size)
            val_end = min_train + ((i + 1) * step_size) if i < self.n_splits - 1 else n
            train_fold = clean_df.iloc[:train_end].copy().reset_index(drop=True)
            val_fold = clean_df.iloc[train_end:val_end].copy().reset_index(drop=True)
            folds.append((train_fold, val_fold))
        return folds


class ModelEvaluator:
    """Evaluates ARIMA, Random Forest, XGBoost, LSTM, and GRU models."""

    def __init__(self, models_dir: Path = config.MODELS_DIR) -> None:
        self.models_dir = models_dir
        self.splitter = TimeSeriesSplitter()

    def evaluate_ticker_horizon(
        self,
        ticker: str,
        horizon: int,
        feature_df: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Evaluate all 5 models on identical validation data, select the best by lowest MAE,
        and evaluate the selected model on the final test set.
        """
        target_col = f"target_price_{horizon}d"
        train_df, val_df, test_df, bounds = self.splitter.split(feature_df, target_col=target_col)

        avail_features = [c for c in DEFAULT_FEATURE_COLUMNS if c in train_df.columns]
        val_targets = val_df[target_col].values
        test_targets = test_df[target_col].values
        val_origins = val_df["Adj_Close"].values
        test_origins = test_df["Adj_Close"].values

        clean_name = ticker.replace(".", "_")

        # Load models
        models = {}
        model_types = [
            ("ARIMA", f"arima_{clean_name}_{horizon}d.joblib", ARIMAForecastModel),
            ("RandomForest", f"rf_{clean_name}_{horizon}d.joblib", RandomForestForecastModel),
            ("XGBoost", f"xgb_{clean_name}_{horizon}d.joblib", XGBoostForecastModel),
            ("LSTM", f"lstm_{clean_name}_{horizon}d.keras", LSTMForecastModel),
            ("GRU", f"gru_{clean_name}_{horizon}d.keras", GRUForecastModel),
        ]

        for name, filename, cls in model_types:
            path = self.models_dir / filename
            if path.exists():
                try:
                    models[name] = cls.load(path)
                except Exception as e:
                    logger.warning(f"Could not load {name} for {ticker} {horizon}d: {e}")

        # Compute Validation Predictions & Metrics
        results = {}
        best_model_name = None
        lowest_val_mae = float("inf")

        for name, model in models.items():
            try:
                # Validation predictions
                val_preds = model.predict(val_df)
                val_metrics = evaluate_forecast(val_targets, val_preds, val_origins)

                # Test predictions (evaluated once)
                test_preds = model.predict(test_df)
                test_metrics = evaluate_forecast(test_targets, test_preds, test_origins)

                val_mae = val_metrics["mae"]
                if np.isfinite(val_mae) and val_mae < lowest_val_mae:
                    lowest_val_mae = val_mae
                    best_model_name = name

                results[name] = {
                    "validation": val_metrics,
                    "test": test_metrics,
                    "val_predictions_sample": [float(p) for p in val_preds[:10]],
                    "test_predictions_sample": [float(p) for p in test_preds[:10]],
                }
            except Exception as exc:
                logger.error(f"Error evaluating {name} on {ticker} {horizon}d: {exc}")
                results[name] = {"error": str(exc)}

        # Mark Selected Best Model
        for name in results:
            if name == best_model_name:
                results[name]["is_selected_best"] = True
                results[name]["selection_reason"] = f"Lowest Validation MAE: ₹ {lowest_val_mae:.2f}"
            else:
                results[name]["is_selected_best"] = False

        # Add Naive Persistence Baseline (y_hat = origin price y_t)
        try:
            naive_val_metrics = evaluate_forecast(val_targets, val_origins, val_origins)
            naive_test_metrics = evaluate_forecast(test_targets, test_origins, test_origins)
            results["NaivePersistence"] = {
                "validation": naive_val_metrics,
                "test": naive_test_metrics,
                "val_predictions_sample": [float(p) for p in val_origins[:10]],
                "test_predictions_sample": [float(p) for p in test_origins[:10]],
                "is_selected_best": False,
                "selection_reason": "Naive Persistence Benchmark (y_hat = y_t)",
                "is_baseline": True,
            }
        except Exception as e:
            logger.warning(f"Could not compute naive baseline for {ticker} {horizon}d: {e}")

        return {
            "ticker": ticker,
            "horizon": horizon,
            "target_col": target_col,
            "split_boundaries": asdict(bounds),
            "selected_best_model": best_model_name,
            "best_validation_mae": lowest_val_mae,
            "models": results,
            "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def evaluate_all(
        self,
        tickers: Optional[List[str]] = None,
        horizons: Optional[List[int]] = None,
    ) -> Dict[str, Any]:
        """Run full evaluation across all tickers and horizons."""
        tickers = tickers or list(config.DEFAULT_EQUITIES.keys())
        horizons = horizons or config.FORECAST_HORIZONS

        eval_summary = {}
        for ticker in tickers:
            clean_name = ticker.replace(".", "_")
            feat_file = config.PROCESSED_DATA_DIR / f"{clean_name}_features.csv"
            if not feat_file.exists():
                continue

            feature_df = pd.read_csv(feat_file)
            eval_summary[ticker] = {}

            for h in horizons:
                res = self.evaluate_ticker_horizon(ticker=ticker, horizon=h, feature_df=feature_df)
                eval_summary[ticker][f"{h}d"] = res

        # Persist Evaluation Report
        eval_artifact = self.models_dir / "evaluation_results.json"
        with open(eval_artifact, "w", encoding="utf-8") as f:
            json.dump(eval_summary, f, indent=2)

        reports_dir = config.REPORTS_DIR
        reports_dir.mkdir(parents=True, exist_ok=True)
        report_file = reports_dir / "model_evaluation_report.json"
        with open(report_file, "w", encoding="utf-8") as rf:
            json.dump(eval_summary, rf, indent=2)

        return eval_summary


def run_full_evaluation() -> Dict[str, Any]:
    evaluator = ModelEvaluator()
    return evaluator.evaluate_all()
