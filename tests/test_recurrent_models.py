"""
StockVision AI — Phase E Recurrent Deep Learning (LSTM & GRU) Unit Tests
Tests sequence tensor construction, shape consistency, model fitting, and serialization.
NOTE: Isolated synthetic data is used strictly for deep learning unit tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import config
from src.models.sequence_utils import create_chronological_sequences
from src.models.recurrent_models import LSTMForecastModel, GRUForecastModel


@pytest.fixture
def synthetic_sequence_df() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Generates synthetic sequential data for LSTM/GRU unit testing."""
    n_samples = 120
    dates = pd.date_range("2023-01-01", periods=n_samples, freq="D")
    
    t = np.arange(n_samples)
    feat_1 = np.sin(t / 5.0)
    feat_2 = np.cos(t / 5.0)
    price = 100.0 + (t * 0.5) + (3.0 * feat_1)
    target_1d = np.roll(price, -1)
    target_1d[-1] = np.nan

    df = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Adj_Close": price,
        "feature_1": feat_1,
        "feature_2": feat_2,
        "target_price_1d": target_1d,
    })
    feature_cols = ["feature_1", "feature_2"]
    train_df = df.iloc[:80].copy()
    val_df = df.iloc[80:110].copy()
    return train_df, val_df, feature_cols


def test_sequence_construction_shapes():
    """Verify 3D tensor sequence dimensions [samples, lookback, features]."""
    n_timesteps = 50
    n_features = 4
    lookback = 10
    
    features = np.random.randn(n_timesteps, n_features).astype(np.float32)
    targets = np.random.randn(n_timesteps).astype(np.float32)
    
    X_seq, y_seq = create_chronological_sequences(features, targets, lookback=lookback)
    expected_samples = n_timesteps - lookback + 1
    
    assert X_seq.shape == (expected_samples, lookback, n_features)
    assert y_seq.shape == (expected_samples,)
    
    # First sequence must span features 0 to 9, target must be target[9]
    np.testing.assert_allclose(X_seq[0], features[0:lookback])
    assert pytest.approx(y_seq[0]) == targets[lookback - 1]


def test_lstm_train_predict_save_load(tmp_path, synthetic_sequence_df):
    """Verify LSTM fits, predicts finite values, serializes, and reloads."""
    train_df, val_df, feature_cols = synthetic_sequence_df
    
    model = LSTMForecastModel(
        ticker="SYNTH.NS",
        horizon=1,
        lookback=10,
        units=16,
        epochs=3,
        batch_size=16,
    )
    model.fit(
        train_df=train_df,
        feature_cols=feature_cols,
        target_col="target_price_1d",
        val_df=val_df,
    )
    
    assert model.is_fitted
    assert "loss" in model.training_history
    
    # Predict
    preds = model.predict(val_df)
    assert len(preds) > 0
    assert np.isfinite(preds).all()
    
    # Save & Reload
    art_path = model.save(tmp_path)
    assert art_path.exists()
    
    reloaded_model = LSTMForecastModel.load(art_path)
    assert reloaded_model.is_fitted
    reloaded_preds = reloaded_model.predict(val_df)
    np.testing.assert_allclose(preds, reloaded_preds, rtol=1e-4)


def test_gru_train_predict_save_load(tmp_path, synthetic_sequence_df):
    """Verify GRU fits, predicts finite values, serializes, and reloads."""
    train_df, val_df, feature_cols = synthetic_sequence_df
    
    model = GRUForecastModel(
        ticker="SYNTH.NS",
        horizon=1,
        lookback=10,
        units=16,
        epochs=3,
        batch_size=16,
    )
    model.fit(
        train_df=train_df,
        feature_cols=feature_cols,
        target_col="target_price_1d",
        val_df=val_df,
    )
    
    assert model.is_fitted
    assert "loss" in model.training_history
    
    preds = model.predict(val_df)
    assert len(preds) > 0
    assert np.isfinite(preds).all()
    
    # Save & Reload
    art_path = model.save(tmp_path)
    assert art_path.exists()
    
    reloaded_model = GRUForecastModel.load(art_path)
    assert reloaded_model.is_fitted
    reloaded_preds = reloaded_model.predict(val_df)
    np.testing.assert_allclose(preds, reloaded_preds, rtol=1e-4)


def test_train_only_scaling_isolation(synthetic_sequence_df):
    """Verify feature and target scalers are fitted exclusively on training rows."""
    train_df, val_df, feature_cols = synthetic_sequence_df
    
    model = LSTMForecastModel(ticker="SYNTH.NS", horizon=1, lookback=10, epochs=1)
    model.fit(
        train_df=train_df,
        feature_cols=feature_cols,
        target_col="target_price_1d",
        val_df=val_df,
    )
    
    clean_train = train_df.dropna(subset=feature_cols + ["target_price_1d"])
    expected_feat_means = clean_train[feature_cols].values.mean(axis=0)
    expected_targ_mean = clean_train[["target_price_1d"]].values.mean(axis=0)
    
    np.testing.assert_allclose(model.feature_scaler.mean_, expected_feat_means, rtol=1e-5)
    np.testing.assert_allclose(model.target_scaler.mean_, expected_targ_mean, rtol=1e-5)


def test_real_recurrent_models_on_disk():
    """Verify that real trained LSTM models exist on disk and produce finite forecasts."""
    lstm_reliance_1d = config.MODELS_DIR / "lstm_RELIANCE_NS_1d.keras"
    assert lstm_reliance_1d.exists(), "lstm_RELIANCE_NS_1d.keras should exist"
    
    model = LSTMForecastModel.load(lstm_reliance_1d)
    assert model.is_fitted
    assert model.horizon == 1
    
    feat_df = pd.read_csv(config.PROCESSED_DATA_DIR / "RELIANCE_NS_features.csv")
    sample_window = feat_df.tail(25)
    pred = model.predict(sample_window)
    assert len(pred) > 0
    assert np.isfinite(pred).all()
    assert pred[0] > 500.0  # Plausible stock price range for Reliance
