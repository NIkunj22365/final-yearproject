"""
StockVision AI — Historical Backtesting and Strategy Simulation Engine
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Provides an event-driven chronological simulation environment for rule-based trading strategies.
Strictly eliminates look-ahead bias through end-of-bar signal generation and next-bar execution.
Incorporates configurable transaction friction (brokerage, taxes/fees, slippage) and cash constraints.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


@dataclass
class BacktestConfig:
    """Configurable assumptions for the historical simulation."""
    initial_capital: float = 100_000.0
    brokerage_pct: float = 0.0005     # 0.05% brokerage per trade
    taxes_fees_pct: float = 0.0005    # 0.05% statutory taxes/exchange charges (STT, GST)
    slippage_pct: float = 0.0005      # 0.05% market impact/slippage
    execution_timing: str = "next_bar_open"  # "next_bar_open" or "next_bar_close"
    benchmark_symbol: str = "^NSEI"
    risk_free_rate: float = 0.065     # ~6.5% annualized Indian risk-free rate

    @property
    def total_fee_pct(self) -> float:
        """Combined brokerage and regulatory fees."""
        return self.brokerage_pct + self.taxes_fees_pct

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Trade:
    """Represents a completed single-asset long trade."""
    trade_id: int
    symbol: str
    entry_date: str
    entry_bar_idx: int
    entry_price_raw: float
    entry_price_executed: float
    exit_date: str
    exit_bar_idx: int
    exit_price_raw: float
    exit_price_executed: float
    shares: int
    gross_pnl: float
    net_pnl: float
    net_return_pct: float
    holding_period_bars: int
    total_costs: float
    entry_reason: str
    exit_reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class BacktestResult:
    """Complete summary of a strategy backtest run."""
    symbol: str
    strategy_name: str
    start_date: str
    end_date: str
    trading_days: int
    initial_capital: float
    final_portfolio_value: float
    cumulative_return_pct: float
    benchmark_return_pct: float
    buy_and_hold_return_pct: float
    annualized_return_pct: Optional[float]
    annualized_volatility_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown_pct: float
    max_drawdown_duration_bars: int
    total_trades: int
    winning_trades: int
    losing_trades: int
    win_rate_pct: float
    profit_factor: float
    total_transaction_costs: float
    turnover_ratio: float
    exposure_pct: float
    equity_curve: pd.DataFrame
    trades: List[Trade]
    assumptions: Dict[str, Any]
    disclaimer: str

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        # Convert equity curve DataFrame to record dictionary for serialization
        data["equity_curve"] = self.equity_curve.to_dict(orient="records")
        data["trades"] = [t.to_dict() for t in self.trades]
        return data

    def save(self, output_dir: Optional[Path] = None) -> Path:
        """Persists backtest results to disk for academic auditability and reproducibility."""
        target_dir = output_dir or (config.REPORTS_DIR / "backtests")
        target_dir.mkdir(parents=True, exist_ok=True)

        clean_symbol = self.symbol.replace(".", "_").replace("^", "")
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        filename = f"backtest_{clean_symbol}_{self.strategy_name}_{ts}.json"
        filepath = target_dir / filename

        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

        logger.info(f"Saved backtest run to {filepath}")
        return filepath


class BaseStrategy:
    """Abstract base class for trading rule strategies."""

    def __init__(self, name: str) -> None:
        self.name = name

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        """
        Generates trading signals using only past and present bar data:
          1  = Buy / Enter Long
          0  = Hold / Cash
         -1  = Sell / Exit Long
        """
        raise NotImplementedError("Strategies must implement generate_signals().")


class MACrossoverStrategy(BaseStrategy):
    """
    Moving Average Crossover (Trend Following):
    Enters Long when Fast SMA crosses above Slow SMA.
    Exits to Cash when Fast SMA crosses below Slow SMA.
    """

    def __init__(self, fast_window: int = 20, slow_window: int = 50) -> None:
        super().__init__(name=f"SMA_Crossover_{fast_window}_{slow_window}")
        self.fast_window = fast_window
        self.slow_window = slow_window

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        price_col = "Adj_Close" if "Adj_Close" in df.columns else "Close"
        prices = df[price_col]

        # Calculate rolling moving averages (trailing, no centering to prevent lookahead)
        fast_sma = prices.rolling(window=self.fast_window, min_periods=self.fast_window).mean()
        slow_sma = prices.rolling(window=self.slow_window, min_periods=self.slow_window).mean()

        # Signal logic: 1 when fast > slow, 0 otherwise
        raw_position = (fast_sma > slow_sma).astype(int)
        # Fill warmup period with 0
        raw_position = raw_position.fillna(0)

        # Difference determines entry (+1) and exit (-1) transitions
        signal = raw_position.diff().fillna(0).astype(int)
        return signal


class RSIMeanReversionStrategy(BaseStrategy):
    """
    RSI Mean Reversion:
    Enters Long when RSI drops below oversold threshold.
    Exits to Cash when RSI recovers above exit threshold.
    """

    def __init__(
        self,
        period: int = 14,
        oversold: float = 30.0,
        exit_threshold: float = 50.0,
    ) -> None:
        super().__init__(name=f"RSI_Reversion_{period}_{int(oversold)}_{int(exit_threshold)}")
        self.period = period
        self.oversold = oversold
        self.exit_threshold = exit_threshold

    def generate_signals(self, df: pd.DataFrame) -> pd.Series:
        # Use existing RSI column if available, else compute from close
        if f"RSI_{self.period}" in df.columns:
            rsi = df[f"RSI_{self.period}"]
        else:
            price_col = "Adj_Close" if "Adj_Close" in df.columns else "Close"
            delta = df[price_col].diff()
            gain = delta.clip(lower=0.0)
            loss = -delta.clip(upper=0.0)
            avg_gain = gain.rolling(window=self.period, min_periods=self.period).mean()
            avg_loss = loss.rolling(window=self.period, min_periods=self.period).mean()
            rs = avg_gain / avg_loss.replace(0.0, np.nan)
            rsi = 100.0 - (100.0 / (1.0 + rs))
            rsi = rsi.fillna(50.0)

        signals = pd.Series(0, index=df.index, dtype=int)
        in_position = False

        for i in range(len(df)):
            current_rsi = rsi.iloc[i]
            if not in_position and current_rsi < self.oversold:
                signals.iloc[i] = 1
                in_position = True
            elif in_position and current_rsi > self.exit_threshold:
                signals.iloc[i] = -1
                in_position = False

        return signals


class BacktestEngine:
    """
    Event-driven historical backtesting simulator.
    Strictly executes at next-bar (t+1) to guarantee zero look-ahead bias.
    """

    def __init__(self, config: Optional[BacktestConfig] = None) -> None:
        self.config = config or BacktestConfig()

    def run(
        self,
        strategy: BaseStrategy,
        asset_df: pd.DataFrame,
        symbol: str,
        benchmark_df: Optional[pd.DataFrame] = None,
    ) -> BacktestResult:
        """
        Executes a chronological simulation of the strategy over the asset price series.
        """
        if asset_df is None or len(asset_df) < 30:
            raise ValueError(f"Insufficient history for {symbol} (at least 30 sessions required).")

        df = asset_df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(by="Date", ascending=True).reset_index(drop=True)

        price_col = "Adj_Close" if "Adj_Close" in df.columns else "Close"
        open_col = "Open" if "Open" in df.columns else price_col

        # 1. Generate end-of-bar signals (strictly at bar t using data up to t)
        signals = strategy.generate_signals(df)

        # Simulation state variables
        capital = self.config.initial_capital
        cash = capital
        shares = 0
        total_costs = 0.0
        total_traded_value = 0.0

        trades: List[Trade] = []
        trade_counter = 0
        active_entry_bar: Optional[int] = None
        active_entry_date: Optional[str] = None
        active_entry_price_raw: float = 0.0
        active_entry_price_exec: float = 0.0

        equity_records = []
        n_bars = len(df)

        # Align Benchmark
        aligned_bm_series = None
        if benchmark_df is not None and not benchmark_df.empty:
            bm = benchmark_df.copy()
            bm["Date"] = pd.to_datetime(bm["Date"])
            bm_price_col = "Adj_Close" if "Adj_Close" in bm.columns else "Close"
            bm = bm.sort_values(by="Date", ascending=True).drop_duplicates(subset=["Date"])
            merged = pd.merge(df[["Date"]], bm[["Date", bm_price_col]], on="Date", how="left")
            merged[bm_price_col] = merged[bm_price_col].ffill().bfill()
            aligned_bm_series = merged[bm_price_col].values

        first_asset_price = float(df[price_col].iloc[0])
        first_bm_price = float(aligned_bm_series[0]) if aligned_bm_series is not None and len(aligned_bm_series) > 0 else 1.0

        # Iteration: Signal at bar t -> Order execution at bar t+1
        pending_action: Optional[str] = None  # "BUY" or "SELL"
        pending_reason: str = ""

        for t in range(n_bars):
            current_date_str = df["Date"].iloc[t].strftime("%Y-%m-%d")
            curr_close = float(df[price_col].iloc[t])
            curr_open = float(df[open_col].iloc[t])

            # Execution happens at bar t based on signal generated at t-1
            exec_price_basis = curr_open if self.config.execution_timing == "next_bar_open" else curr_close

            if pending_action == "BUY" and shares == 0:
                # Apply slippage on buy: pay slightly higher price
                exec_price = exec_price_basis * (1.0 + self.config.slippage_pct)
                fee_rate = self.config.total_fee_pct

                # Max shares affordable considering fees
                affordable_shares = int(cash / (exec_price * (1.0 + fee_rate)))
                if affordable_shares > 0:
                    order_cost = affordable_shares * exec_price
                    fees = order_cost * fee_rate
                    total_outlay = order_cost + fees

                    cash -= total_outlay
                    shares = affordable_shares
                    total_costs += fees
                    total_traded_value += order_cost

                    active_entry_bar = t
                    active_entry_date = current_date_str
                    active_entry_price_raw = exec_price_basis
                    active_entry_price_exec = exec_price

            elif pending_action == "SELL" and shares > 0:
                # Apply slippage on sell: receive slightly lower price
                exec_price = exec_price_basis * (1.0 - self.config.slippage_pct)
                fee_rate = self.config.total_fee_pct

                gross_proceeds = shares * exec_price
                fees = gross_proceeds * fee_rate
                net_proceeds = gross_proceeds - fees

                cash += net_proceeds
                total_costs += fees
                total_traded_value += gross_proceeds

                # Record completed trade
                trade_counter += 1
                gross_pnl = (exec_price - active_entry_price_exec) * shares
                net_pnl = gross_proceeds - (shares * active_entry_price_exec) - fees
                net_return = (net_pnl / (shares * active_entry_price_exec)) * 100.0 if active_entry_price_exec > 0 else 0.0

                trades.append(
                    Trade(
                        trade_id=trade_counter,
                        symbol=symbol,
                        entry_date=active_entry_date or "",
                        entry_bar_idx=active_entry_bar or 0,
                        entry_price_raw=round(active_entry_price_raw, 2),
                        entry_price_executed=round(active_entry_price_exec, 2),
                        exit_date=current_date_str,
                        exit_bar_idx=t,
                        exit_price_raw=round(exec_price_basis, 2),
                        exit_price_executed=round(exec_price, 2),
                        shares=shares,
                        gross_pnl=round(gross_pnl, 2),
                        net_pnl=round(net_pnl, 2),
                        net_return_pct=round(net_return, 2),
                        holding_period_bars=t - (active_entry_bar or 0),
                        total_costs=round(fees, 2),
                        entry_reason="Signal Crossover",
                        exit_reason="Exit Signal",
                    )
                )

                shares = 0
                active_entry_bar = None
                active_entry_date = None

            # Mark to market at bar t close
            holdings_val = shares * curr_close
            portfolio_val = cash + holdings_val

            # Buy and hold value on identical starting capital basis
            bnh_val = (curr_close / first_asset_price) * self.config.initial_capital

            # Benchmark value
            if aligned_bm_series is not None and first_bm_price > 0:
                bm_val = (aligned_bm_series[t] / first_bm_price) * self.config.initial_capital
            else:
                bm_val = self.config.initial_capital

            equity_records.append({
                "Date": df["Date"].iloc[t],
                "Portfolio_Value": round(portfolio_val, 2),
                "Cash": round(cash, 2),
                "Holdings_Value": round(holdings_val, 2),
                "Benchmark_Value": round(bm_val, 2),
                "Buy_And_Hold_Value": round(bnh_val, 2),
                "Position": 1 if shares > 0 else 0,
            })

            # Check signal at end of bar t for next bar (t+1) execution
            sig = signals.iloc[t]
            if sig == 1:
                pending_action = "BUY"
                pending_reason = "Signal Buy"
            elif sig == -1:
                pending_action = "SELL"
                pending_reason = "Signal Exit"
            else:
                pending_action = None

        equity_df = pd.DataFrame(equity_records)

        # 2. Compute Performance & Risk Metrics
        final_val = float(equity_df["Portfolio_Value"].iloc[-1])
        cum_ret_pct = round(((final_val - self.config.initial_capital) / self.config.initial_capital) * 100.0, 2)
        bnh_ret_pct = round(((equity_df["Buy_And_Hold_Value"].iloc[-1] - self.config.initial_capital) / self.config.initial_capital) * 100.0, 2)
        bm_ret_pct = round(((equity_df["Benchmark_Value"].iloc[-1] - self.config.initial_capital) / self.config.initial_capital) * 100.0, 2)

        # Annualized return (only if >= 126 trading days / ~6 months)
        ann_ret_pct = None
        if n_bars >= 126:
            years = n_bars / 252.0
            if final_val > 0:
                cagr = (final_val / self.config.initial_capital) ** (1.0 / years) - 1.0
                ann_ret_pct = round(cagr * 100.0, 2)

        # Daily portfolio returns
        daily_returns = equity_df["Portfolio_Value"].pct_change().dropna()
        ann_vol_pct = 0.0
        sharpe_ratio = 0.0
        sortino_ratio = 0.0

        if len(daily_returns) > 10:
            vol = float(daily_returns.std())
            ann_vol = vol * math.sqrt(252)
            ann_vol_pct = round(ann_vol * 100.0, 2)

            daily_rf = (1.0 + self.config.risk_free_rate) ** (1.0 / 252.0) - 1.0
            excess_returns = daily_returns - daily_rf
            mean_excess = float(excess_returns.mean())

            if ann_vol > 1e-6:
                sharpe_ratio = round((mean_excess * 252) / ann_vol, 2)

            # Downside volatility for Sortino
            downside = daily_returns[daily_returns < 0]
            if len(downside) > 0:
                downside_dev = float(downside.std()) * math.sqrt(252)
                if downside_dev > 1e-6:
                    sortino_ratio = round((mean_excess * 252) / downside_dev, 2)

        # Drawdown Dynamics
        peak = equity_df["Portfolio_Value"].cummax()
        drawdown = (equity_df["Portfolio_Value"] - peak) / peak
        equity_df["Drawdown_Pct"] = np.round(drawdown * 100.0, 2)
        max_dd_pct = round(float(drawdown.min()) * 100.0, 2)

        # Maximum Drawdown duration in bars
        is_in_dd = drawdown < 0
        dd_lengths = []
        cur_len = 0
        for in_dd in is_in_dd:
            if in_dd:
                cur_len += 1
            else:
                if cur_len > 0:
                    dd_lengths.append(cur_len)
                cur_len = 0
        if cur_len > 0:
            dd_lengths.append(cur_len)
        max_dd_duration = max(dd_lengths) if dd_lengths else 0

        # Trade Analytics
        tot_trades = len(trades)
        winning_trades = sum(1 for t in trades if t.net_pnl > 0)
        losing_trades = sum(1 for t in trades if t.net_pnl <= 0)
        win_rate = round((winning_trades / tot_trades) * 100.0, 2) if tot_trades > 0 else 0.0

        gross_profits = sum(t.net_pnl for t in trades if t.net_pnl > 0)
        gross_losses = abs(sum(t.net_pnl for t in trades if t.net_pnl < 0))
        profit_factor = round(gross_profits / gross_losses, 2) if gross_losses > 0 else (99.0 if gross_profits > 0 else 0.0)

        # Turnover & Market Exposure
        avg_equity = float(equity_df["Portfolio_Value"].mean())
        turnover = round((total_traded_value / avg_equity), 2) if avg_equity > 0 else 0.0
        exposure_pct = round(float(equity_df["Position"].mean()) * 100.0, 2)

        disclaimer = (
            "HISTORICAL SIMULATION DISCLAIMER: Results are generated through retrospective backtesting "
            "and do NOT represent actual trading profits or guaranteed future returns. Past performance "
            "does not guarantee future results. Frictional costs are model approximations."
        )

        return BacktestResult(
            symbol=symbol,
            strategy_name=strategy.name,
            start_date=df["Date"].iloc[0].strftime("%Y-%m-%d"),
            end_date=df["Date"].iloc[-1].strftime("%Y-%m-%d"),
            trading_days=n_bars,
            initial_capital=self.config.initial_capital,
            final_portfolio_value=round(final_val, 2),
            cumulative_return_pct=cum_ret_pct,
            benchmark_return_pct=bm_ret_pct,
            buy_and_hold_return_pct=bnh_ret_pct,
            annualized_return_pct=ann_ret_pct,
            annualized_volatility_pct=ann_vol_pct,
            sharpe_ratio=sharpe_ratio,
            sortino_ratio=sortino_ratio,
            max_drawdown_pct=max_dd_pct,
            max_drawdown_duration_bars=max_dd_duration,
            total_trades=tot_trades,
            winning_trades=winning_trades,
            losing_trades=losing_trades,
            win_rate_pct=win_rate,
            profit_factor=profit_factor,
            total_transaction_costs=round(total_costs, 2),
            turnover_ratio=turnover,
            exposure_pct=exposure_pct,
            equity_curve=equity_df,
            trades=trades,
            assumptions=self.config.to_dict(),
            disclaimer=disclaimer,
        )
