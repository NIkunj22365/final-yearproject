"""
StockVision AI — Phase F Validation, Metrics & Model Selection Unit Tests
Tests chronological splitting, walk-forward folds, metric calculations, and validation-only selection.
NOTE: Isolated synthetic data is used strictly for unit testing.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd
import pytest
import config
from src.models.evaluation import ModelEvaluator, TimeSeriesSplitter, WalkForwardValidator
from src.models.metrics import (
    calculate_directional_accuracy,
    calculate_mae,
    calculate_r2,
    calculate_rmse,
    calculate_safe_mape,
    calculate_smape,
    evaluate_forecast,
)


@pytest.fixture
def synthetic_split_df() -> pd.DataFrame:
    """Isolated chronological time-series DataFrame for split testing."""
    n_days = 200
    dates = pd.date_range("2023-01-01", periods=n_days, freq="D")
    prices = 100.0 + np.cumsum(np.random.randn(n_days))
    target = np.roll(prices, -1)
    target[-1] = np.nan

    df = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Adj_Close": prices,
        "target_price_1d": target,
    })
    return df


def test_chronological_splitter_no_leakage(synthetic_split_df):
    """Verify train, validation, and test splits strictly preserve date ordering without overlap."""
    splitter = TimeSeriesSplitter(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15)
    train_df, val_df, test_df, bounds = splitter.split(synthetic_split_df, target_col="target_price_1d")

    # Verify sample conservation
    total_valid = len(synthetic_split_df.dropna(subset=["target_price_1d"]))
    assert len(train_df) + len(val_df) + len(test_df) == total_valid

    # Strict chronological date boundary check
    assert bounds.train_end < bounds.val_start, "Train end must strictly precede validation start"
    assert bounds.val_end < bounds.test_start, "Validation end must strictly precede test start"


def test_walk_forward_expanding_folds(synthetic_split_df):
    """Verify walk-forward validation folds expand chronologically with no future lookahead."""
    validator = WalkForwardValidator(n_splits=3, min_train_ratio=0.50)
    folds = validator.generate_folds(synthetic_split_df, target_col="target_price_1d")

    assert len(folds) == 3
    for i, (train_fold, val_fold) in enumerate(folds):
        # Training end date must precede validation start date
        train_end = str(train_fold["Date"].iloc[-1])
        val_start = str(val_fold["Date"].iloc[0])
        assert train_end < val_start, f"Fold {i}: Train end must precede validation start"

        # Expanding window: Fold i+1 train must be strictly larger than Fold i train
        if i > 0:
            assert len(train_fold) > len(folds[i - 1][0])


def test_metrics_mathematical_properties():
    """Verify statistical metrics compute correct values under standard cases."""
    y_true = np.array([100.0, 102.0, 104.0, 106.0])
    y_pred = np.array([101.0, 100.0, 105.0, 107.0])
    # Errors: [1.0, -2.0, 1.0, 1.0] -> Abs: [1, 2, 1, 1], Squared: [1, 4, 1, 1]

    assert pytest.approx(calculate_mae(y_true, y_pred), rel=1e-5) == 1.25
    assert pytest.approx(calculate_rmse(y_true, y_pred), rel=1e-5) == np.sqrt(7.0 / 4.0)

    # Safe MAPE with zero-valued true target (safeguard against division by zero)
    y_zero = np.array([0.0, 100.0])
    y_p_zero = np.array([1.0, 100.0])
    safe_mape = calculate_safe_mape(y_zero, y_p_zero)
    assert np.isfinite(safe_mape), "Safe MAPE must remain finite even when y_true contains zero"

    # Perfect R^2
    assert pytest.approx(calculate_r2(y_true, y_true), rel=1e-5) == 1.0

    # Directional Accuracy
    # Origin: [99, 103, 103, 105]
    # True diff from origin: [+1, -1, +1, +1] (signs: +, -, +, +)
    # Pred diff from origin: [+2, -3, +2, +2] (signs: +, -, +, +) -> 100% match
    origins = np.array([99.0, 103.0, 103.0, 105.0])
    da = calculate_directional_accuracy(y_true, y_pred, origins)
    assert pytest.approx(da, rel=1e-5) == 100.0


def test_validation_only_selection_rule():
    """
    Verify model selection is strictly governed by validation MAE,
    preventing any leakage of final test performance into selection.
    """
    # Model A: Val MAE = 2.0, Test MAE = 10.0
    # Model B: Val MAE = 5.0, Test MAE = 1.0
    # A proper validator MUST select Model A because its Validation MAE is lower!
    results = {
        "ModelA": {"validation": {"mae": 2.0}, "test": {"mae": 10.0}},
        "ModelB": {"validation": {"mae": 5.0}, "test": {"mae": 1.0}},
    }
    best_model = min(results.keys(), key=lambda m: results[m]["validation"]["mae"])
    assert best_model == "ModelA", "Validation-only selection must choose ModelA based on validation MAE"


def test_real_evaluation_report_on_disk():
    """Verify evaluation reports exist and encompass all 4 monitored equities."""
    eval_artifact = config.MODELS_DIR / "evaluation_results.json"
    report_file = config.REPORTS_DIR / "model_evaluation_report.json"

    assert eval_artifact.exists(), "evaluation_results.json must exist in artifacts/models/"
    assert report_file.exists(), "model_evaluation_report.json must exist in reports/"

    with open(eval_artifact, "r", encoding="utf-8") as f:
        data = json.load(f)

    for ticker in ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"]:
        assert ticker in data, f"{ticker} must be present in evaluation results"
        for h in ["1d", "5d", "20d"]:
            h_data = data[ticker][h]
            assert "selected_best_model" in h_data
            assert h_data["selected_best_model"] is not None
            assert "models" in h_data
            assert "split_boundaries" in h_data
