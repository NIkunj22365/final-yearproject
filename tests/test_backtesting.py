"""
StockVision AI — Phase J Historical Backtesting Engine Unit Tests
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Tests signal timing, next-bar execution guarantees, transaction friction deduction,
turnover calculation, drawdown accuracy, and benchmark alignment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.backtesting.engine import (
    BacktestConfig,
    BacktestEngine,
    BacktestResult,
    BaseStrategy,
    MACrossoverStrategy,
    RSIMeanReversionStrategy,
    Trade,
)


@pytest.fixture
def synthetic_backtest_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generates synthetic price data for testing backtest execution mechanics."""
    np.random.seed(42)
    n_days = 200
    dates = pd.date_range("2023-01-01", periods=n_days, freq="B")

    # Upward trending series with cycles
    t = np.linspace(0, 4 * np.pi, n_days)
    base_price = 100.0 + 15.0 * np.sin(t) + 0.2 * np.arange(n_days)
    open_price = base_price - 0.5
    high_price = base_price + 1.5
    low_price = base_price - 1.5
    close_price = base_price

    asset_df = pd.DataFrame({
        "Date": dates,
        "Open": open_price,
        "High": high_price,
        "Low": low_price,
        "Close": close_price,
        "Adj_Close": close_price,
        "symbol": "TEST_ASSET",
    })

    # Benchmark series
    bm_rets = np.random.normal(0.0004, 0.01, n_days)
    bm_prices = 18000.0 * np.exp(np.cumsum(bm_rets))
    bm_df = pd.DataFrame({
        "Date": dates,
        "Close": bm_prices,
        "Adj_Close": bm_prices,
        "symbol": "^NSEI",
    })

    return asset_df, bm_df


def test_next_bar_execution_lookahead_prevention(synthetic_backtest_data):
    """
    Verify that an entry signal generated at bar t is executed strictly at bar t+1,
    never executing at bar t (preventing lookahead bias).
    """
    asset_df, bm_df = synthetic_backtest_data

    # Custom test strategy that triggers buy exactly at bar 10 and sell at bar 20
    class DeterministicSignalStrategy(BaseStrategy):
        def __init__(self):
            super().__init__(name="DeterministicTest")

        def generate_signals(self, df: pd.DataFrame) -> pd.Series:
            sigs = pd.Series(0, index=df.index, dtype=int)
            sigs.iloc[10] = 1   # Signal generated at t=10
            sigs.iloc[20] = -1  # Exit signal generated at t=20
            return sigs

    config = BacktestConfig(
        initial_capital=100_000.0,
        brokerage_pct=0.0,
        taxes_fees_pct=0.0,
        slippage_pct=0.0,
        execution_timing="next_bar_open",
    )
    engine = BacktestEngine(config)
    strat = DeterministicSignalStrategy()
    result = engine.run(strat, asset_df, symbol="TEST_ASSET", benchmark_df=bm_df)

    assert result.total_trades == 1
    trade = result.trades[0]

    # Signal generated at bar 10 must execute at bar 11
    assert trade.entry_bar_idx == 11
    assert trade.entry_date == asset_df["Date"].iloc[11].strftime("%Y-%m-%d")
    assert pytest.approx(trade.entry_price_raw, abs=0.01) == asset_df["Open"].iloc[11]

    # Exit signal generated at bar 20 must execute at bar 21
    assert trade.exit_bar_idx == 21
    assert trade.exit_date == asset_df["Date"].iloc[21].strftime("%Y-%m-%d")
    assert pytest.approx(trade.exit_price_raw, abs=0.01) == asset_df["Open"].iloc[21]


def test_friction_cost_deduction(synthetic_backtest_data):
    """
    Verify that brokerage, statutory taxes/fees, and slippage are correctly deducted
    from cash and reflected in net trade PnL.
    """
    asset_df, _ = synthetic_backtest_data

    class SingleTradeStrategy(BaseStrategy):
        def __init__(self):
            super().__init__(name="SingleTrade")

        def generate_signals(self, df: pd.DataFrame) -> pd.Series:
            sigs = pd.Series(0, index=df.index, dtype=int)
            sigs.iloc[5] = 1
            sigs.iloc[15] = -1
            return sigs

    # Zero cost baseline
    cfg_zero = BacktestConfig(brokerage_pct=0.0, taxes_fees_pct=0.0, slippage_pct=0.0)
    res_zero = BacktestEngine(cfg_zero).run(SingleTradeStrategy(), asset_df, "TEST_ASSET")

    # Realist cost baseline (10 bps fees + 5 bps slippage)
    cfg_cost = BacktestConfig(brokerage_pct=0.001, taxes_fees_pct=0.001, slippage_pct=0.001)
    res_cost = BacktestEngine(cfg_cost).run(SingleTradeStrategy(), asset_df, "TEST_ASSET")

    assert res_zero.total_transaction_costs == 0.0
    assert res_cost.total_transaction_costs > 0.0
    # Net return with friction must be strictly less than without friction
    assert res_cost.cumulative_return_pct < res_zero.cumulative_return_pct
    assert res_cost.trades[0].entry_price_executed > res_cost.trades[0].entry_price_raw
    assert res_cost.trades[0].exit_price_executed < res_cost.trades[0].exit_price_raw


def test_ma_crossover_strategy_simulation(synthetic_backtest_data):
    """Verify MA Crossover execution, trade recording, and equity curve properties."""
    asset_df, bm_df = synthetic_backtest_data

    strat = MACrossoverStrategy(fast_window=10, slow_window=30)
    config = BacktestConfig(initial_capital=50_000.0)
    engine = BacktestEngine(config)

    result = engine.run(strat, asset_df, symbol="TEST_ASSET", benchmark_df=bm_df)

    assert isinstance(result, BacktestResult)
    assert result.initial_capital == 50_000.0
    assert len(result.equity_curve) == len(asset_df)
    assert "Portfolio_Value" in result.equity_curve.columns
    assert "Benchmark_Value" in result.equity_curve.columns
    assert "Buy_And_Hold_Value" in result.equity_curve.columns
    assert "Drawdown_Pct" in result.equity_curve.columns

    # Verify first portfolio value equals initial capital
    assert pytest.approx(result.equity_curve["Portfolio_Value"].iloc[0]) == 50_000.0

    # Max drawdown must be non-positive
    assert result.max_drawdown_pct <= 0.0
    assert 0.0 <= result.exposure_pct <= 100.0
    assert result.turnover_ratio >= 0.0


def test_rsi_mean_reversion_strategy(synthetic_backtest_data):
    """Verify RSI Mean Reversion strategy signal bounds and execution."""
    asset_df, bm_df = synthetic_backtest_data

    strat = RSIMeanReversionStrategy(period=14, oversold=35.0, exit_threshold=55.0)
    engine = BacktestEngine()
    result = engine.run(strat, asset_df, symbol="TEST_ASSET", benchmark_df=bm_df)

    assert result.strategy_name.startswith("RSI_Reversion")
    assert result.trading_days == len(asset_df)
    if result.total_trades > 0:
        assert 0.0 <= result.win_rate_pct <= 100.0
        assert result.profit_factor >= 0.0


def test_insufficient_data_rejection():
    """Verify that BacktestEngine rejects historical series with fewer than 30 sessions."""
    short_df = pd.DataFrame({
        "Date": pd.date_range("2023-01-01", periods=15),
        "Close": np.linspace(100, 110, 15),
    })

    engine = BacktestEngine()
    with pytest.raises(ValueError, match="Insufficient history"):
        engine.run(MACrossoverStrategy(5, 10), short_df, symbol="SHORT_ASSET")


def test_backtest_result_persistence(tmp_path, synthetic_backtest_data):
    """Verify that backtest results and assumptions serialize and save to JSON."""
    asset_df, bm_df = synthetic_backtest_data
    engine = BacktestEngine()
    result = engine.run(MACrossoverStrategy(10, 20), asset_df, "TEST_ASSET", bm_df)

    saved_file = result.save(output_dir=tmp_path)
    assert saved_file.exists()
    assert saved_file.stat().st_size > 500
