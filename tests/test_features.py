"""
StockVision AI — Phase C Feature Engineering Unit Tests
Tests mathematical correctness, warm-up NaNs, leakage prevention, and target alignment.
NOTE: Isolated synthetic data is used strictly for unit testing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import config
from src.data.features import FeatureEngineer, FEATURE_REGISTRY


@pytest.fixture
def synthetic_equity_df() -> pd.DataFrame:
    """Isolated synthetic OHLCV sequence for indicator unit testing."""
    n_days = 250
    dates = pd.date_range("2023-01-01", periods=n_days, freq="B")
    
    # Deterministic price series: baseline 100 + linear trend + sine oscillation
    t = np.arange(n_days)
    close_prices = 100.0 + (t * 0.2) + (5.0 * np.sin(t / 5.0))
    
    df = pd.DataFrame({
        "Date": dates.strftime("%Y-%m-%d"),
        "Open": close_prices - 0.5,
        "High": close_prices + 1.5,
        "Low": close_prices - 1.5,
        "Close": close_prices,
        "Adj_Close": close_prices,
        "Volume": [100000 + (i * 500) for i in range(n_days)],
        "Dividends": [0.0] * n_days,
        "Stock_Splits": [0.0] * n_days,
        "Symbol": "SYNTH.NS",
        "Provider": "unit_test",
        "Retrieval_Timestamp": "2024-01-01T00:00:00Z",
    })
    return df


@pytest.fixture
def engineer() -> FeatureEngineer:
    return FeatureEngineer(horizons=[1, 5, 20])


def test_sma_calculation_and_warmup(engineer: FeatureEngineer, synthetic_equity_df: pd.DataFrame):
    """Verify SMA 20 has exactly 19 leading NaNs and equals the uncentered arithmetic mean."""
    df_feat = engineer.compute_features(synthetic_equity_df)
    
    # First 19 rows should be NaN for a 20-period rolling window
    assert df_feat["SMA_20"].iloc[:19].isna().all(), "First 19 entries of SMA_20 must be NaN"
    assert not np.isnan(df_feat["SMA_20"].iloc[19]), "The 20th entry of SMA_20 must be finite"
    
    # Verify exact numerical mean of the first 20 bars
    expected_mean = synthetic_equity_df["Adj_Close"].iloc[:20].mean()
    assert pytest.approx(df_feat["SMA_20"].iloc[19], rel=1e-5) == expected_mean


def test_rsi_bounds(engineer: FeatureEngineer, synthetic_equity_df: pd.DataFrame):
    """Verify RSI 14 remains strictly bounded between 0 and 100."""
    df_feat = engineer.compute_features(synthetic_equity_df)
    
    # Valid numeric rows
    valid_rsi = df_feat["RSI_14"].dropna()
    assert (valid_rsi >= 0.0).all() and (valid_rsi <= 100.0).all(), "RSI must lie in [0, 100]"


def test_bollinger_bands_geometry(engineer: FeatureEngineer, synthetic_equity_df: pd.DataFrame):
    """Verify Upper Band >= Middle Band >= Lower Band."""
    df_feat = engineer.compute_features(synthetic_equity_df)
    
    valid_bb = df_feat.dropna(subset=["BB_upper_20", "BB_middle_20", "BB_lower_20"])
    assert (valid_bb["BB_upper_20"] >= valid_bb["BB_middle_20"]).all()
    assert (valid_bb["BB_middle_20"] >= valid_bb["BB_lower_20"]).all()
    assert (valid_bb["BB_bandwidth_20"] >= 0.0).all()


def test_atr_non_negativity(engineer: FeatureEngineer, synthetic_equity_df: pd.DataFrame):
    """Verify Average True Range is strictly non-negative."""
    df_feat = engineer.compute_features(synthetic_equity_df)
    valid_atr = df_feat["ATR_14"].dropna()
    assert (valid_atr >= 0.0).all(), "ATR must always be non-negative"


def test_zero_lookahead_leakage(engineer: FeatureEngineer, synthetic_equity_df: pd.DataFrame):
    """
    MATHEMATICAL PROOF OF LEAKAGE PREVENTION:
    Altering prices in the future (t > 100) must NOT affect any feature computed at t <= 100.
    """
    df_original = engineer.compute_features(synthetic_equity_df)
    
    # Create corrupted future dataframe where prices after t=100 are multiplied by 10
    corrupted_df = synthetic_equity_df.copy()
    corrupted_df.loc[101:, ["Open", "High", "Low", "Close", "Adj_Close"]] *= 10.0
    df_corrupted = engineer.compute_features(corrupted_df)
    
    # Check all feature columns up to t = 100
    feature_cols = [
        "return_1d", "return_5d", "return_lag_1", "return_lag_5",
        "SMA_20", "SMA_50", "EMA_12", "EMA_26", "RSI_14",
        "MACD_line", "MACD_signal", "BB_upper_20", "ATR_14"
    ]
    
    for col in feature_cols:
        orig_slice = df_original.loc[:100, col].fillna(-999.0)
        corr_slice = df_corrupted.loc[:100, col].fillna(-999.0)
        np.testing.assert_allclose(
            orig_slice.values,
            corr_slice.values,
            rtol=1e-5,
            err_msg=f"Lookahead leakage detected in column {col} at t <= 100!"
        )


def test_target_horizons_and_trailing_nans(engineer: FeatureEngineer, synthetic_equity_df: pd.DataFrame):
    """Verify target horizons align with future dates and produce trailing NaNs."""
    df_feat = engineer.compute_features(synthetic_equity_df)
    
    # Target price 1d at row 0 must equal Adj_Close at row 1
    assert pytest.approx(df_feat["target_price_1d"].iloc[0], rel=1e-5) == synthetic_equity_df["Adj_Close"].iloc[1]
    
    # Target price 5d at row 10 must equal Adj_Close at row 15
    assert pytest.approx(df_feat["target_price_5d"].iloc[10], rel=1e-5) == synthetic_equity_df["Adj_Close"].iloc[15]
    
    # Trailing NaNs: target_price_5d must have exactly 5 trailing NaNs
    assert df_feat["target_price_5d"].iloc[-5:].isna().all()
    assert not df_feat["target_price_5d"].iloc[:-5].isna().any()
    
    # Trailing NaNs: target_price_20d must have exactly 20 trailing NaNs
    assert df_feat["target_price_20d"].iloc[-20:].isna().all()


def test_benchmark_alignment_with_dates(engineer: FeatureEngineer, synthetic_equity_df: pd.DataFrame):
    """Verify benchmark data aligns on date without lookahead."""
    # Create matching synthetic NIFTY benchmark
    bench_df = pd.DataFrame({
        "Date": synthetic_equity_df["Date"],
        "Adj_Close": [20000.0 + (i * 10) for i in range(len(synthetic_equity_df))],
    })
    df_feat = engineer.compute_features(synthetic_equity_df, nifty_df=bench_df)
    assert "benchmark_nifty_return" in df_feat.columns
    # First return is 0 or NaN/fill, second return should be (20010 - 20000) / 20000 = 0.0005
    assert pytest.approx(df_feat["benchmark_nifty_return"].iloc[1], rel=1e-4) == 0.0005


def test_real_feature_matrix_files():
    """Verify real generated feature tables exist on disk and meet quality standards."""
    feature_files = list(config.PROCESSED_DATA_DIR.glob("*_features.csv"))
    assert len(feature_files) >= 4, f"Expected at least 4 feature files, found {len(feature_files)}"
    
    # Check RELIANCE feature table
    reliance_file = config.PROCESSED_DATA_DIR / "RELIANCE_NS_features.csv"
    assert reliance_file.exists()
    rel_df = pd.read_csv(reliance_file)
    assert len(rel_df) > 2000
    assert "SMA_200" in rel_df.columns
    assert "RSI_14" in rel_df.columns
    assert "target_price_1d" in rel_df.columns
    assert "target_return_5d" in rel_df.columns
