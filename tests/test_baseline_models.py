"""
StockVision AI — Phase D Baseline Models Unit Tests
Tests ARIMA, Random Forest, and XGBoost training, prediction, serialization, and reload.
NOTE: Isolated synthetic data is used strictly for model unit testing.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
import pytest
import config
from src.models.arima_model import ARIMAForecastModel
from src.models.random_forest_model import RandomForestForecastModel
from src.models.xgboost_model import XGBoostForecastModel


@pytest.fixture
def synthetic_train_test_data() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Creates isolated synthetic training and testing sets with engineered features."""
    n_samples = 150
    dates = pd.date_range("2023-01-01", periods=n_samples, freq="D")
    
    # Simple synthetic features
    x1 = np.linspace(10.0, 50.0, n_samples)
    x2 = np.sin(np.linspace(0, 10, n_samples))
    adj_close = 100.0 + x1 + (5.0 * x2)
    # Target 1-step ahead price
    target_1d = np.roll(adj_close, -1)
    target_1d[-1] = np.nan

    df = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Adj_Close": adj_close,
        "feature_1": x1,
        "feature_2": x2,
        "target_price_1d": target_1d,
    })
    
    feature_cols = ["feature_1", "feature_2"]
    train_df = df.iloc[:100].copy()
    test_df = df.iloc[100:140].copy()
    return train_df, test_df, feature_cols


def test_arima_train_predict_save_load(tmp_path, synthetic_train_test_data):
    """Verify ARIMA fits, predicts finite values, saves, and reloads identically."""
    train_df, test_df, _ = synthetic_train_test_data
    
    model = ARIMAForecastModel(ticker="SYNTH.NS", horizon=1, order=(1, 1, 0))
    model.fit(train_df=train_df, target_col="target_price_1d", auto_select_order=False)
    
    preds = model.predict(test_df)
    assert len(preds) == len(test_df)
    assert np.isfinite(preds).all()
    
    # Save and reload
    art_path = model.save(tmp_path)
    assert art_path.exists()
    
    reloaded_model = ARIMAForecastModel.load(art_path)
    reloaded_preds = reloaded_model.predict(test_df)
    np.testing.assert_allclose(preds, reloaded_preds, rtol=1e-5)
    
    # Metadata check
    meta = model.get_metadata()
    assert meta is not None
    assert meta.ticker == "SYNTH.NS"
    assert meta.horizon == 1


def test_random_forest_train_predict_save_load(tmp_path, synthetic_train_test_data):
    """Verify Random Forest fits, scales, predicts, saves, and reloads identically."""
    train_df, test_df, feature_cols = synthetic_train_test_data
    
    model = RandomForestForecastModel(ticker="SYNTH.NS", horizon=1, n_estimators=20, max_depth=4)
    model.fit(train_df=train_df, feature_cols=feature_cols, target_col="target_price_1d")
    
    preds = model.predict(test_df)
    assert len(preds) == len(test_df)
    assert np.isfinite(preds).all()
    
    # Save and reload
    art_path = model.save(tmp_path)
    assert art_path.exists()
    
    reloaded_model = RandomForestForecastModel.load(art_path)
    reloaded_preds = reloaded_model.predict(test_df)
    np.testing.assert_allclose(preds, reloaded_preds, rtol=1e-5)


def test_xgboost_train_predict_save_load(tmp_path, synthetic_train_test_data):
    """Verify XGBoost fits, scales, predicts, saves, and reloads identically."""
    train_df, test_df, feature_cols = synthetic_train_test_data
    
    model = XGBoostForecastModel(ticker="SYNTH.NS", horizon=1, n_estimators=20, max_depth=3)
    model.fit(train_df=train_df, feature_cols=feature_cols, target_col="target_price_1d")
    
    preds = model.predict(test_df)
    assert len(preds) == len(test_df)
    assert np.isfinite(preds).all()
    
    # Save and reload
    art_path = model.save(tmp_path)
    assert art_path.exists()
    
    reloaded_model = XGBoostForecastModel.load(art_path)
    reloaded_preds = reloaded_model.predict(test_df)
    np.testing.assert_allclose(preds, reloaded_preds, rtol=1e-5)


def test_scaler_train_only_fit(synthetic_train_test_data):
    """Verify standard scaler statistics match training set only."""
    train_df, test_df, feature_cols = synthetic_train_test_data
    
    model = XGBoostForecastModel(ticker="SYNTH.NS", horizon=1)
    model.fit(train_df=train_df, feature_cols=feature_cols, target_col="target_price_1d")
    
    # Scaler mean must match X_train mean, NOT combined train+test mean
    expected_means = train_df[feature_cols].values.mean(axis=0)
    np.testing.assert_allclose(model.scaler.mean_, expected_means, rtol=1e-5)


def test_real_saved_models_on_disk():
    """Verify that real trained models exist in artifacts/ and can generate predictions."""
    reg_file = config.MODELS_DIR / "training_registry.json"
    assert reg_file.exists(), "training_registry.json must be present"
    
    # Test loading real RELIANCE XGBoost 1d model
    rf_reliance_1d = config.MODELS_DIR / "xgb_RELIANCE_NS_1d.joblib"
    assert rf_reliance_1d.exists()
    
    model = XGBoostForecastModel.load(rf_reliance_1d)
    assert model.is_fitted
    assert model.horizon == 1
    assert model.ticker == "RELIANCE.NS"
    
    # Load feature row
    feat_df = pd.read_csv(config.PROCESSED_DATA_DIR / "RELIANCE_NS_features.csv")
    sample_row = feat_df.tail(2)
    pred = model.predict(sample_row)
    assert len(pred) == 2
    assert np.isfinite(pred).all()
    assert pred[0] > 500.0  # Sensible stock price level for Reliance
