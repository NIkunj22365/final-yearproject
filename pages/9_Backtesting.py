"""
StockVision AI — Page 9: Historical Strategy Simulation & Backtesting
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np

import config
from src.backtesting.engine import (
    BacktestConfig,
    BacktestEngine,
    MACrossoverStrategy,
    RSIMeanReversionStrategy,
)
from src.utils.ui_helpers import (
    apply_custom_theme,
    render_academic_disclaimer,
    render_sidebar_header_and_footer,
    load_cached_stock_data,
)

st.set_page_config(
    page_title=f"{config.PROJECT_TITLE} — Historical Backtesting",
    page_icon="⏪",
    layout="wide",
)

apply_custom_theme()
render_sidebar_header_and_footer(active_phase="Phase J Complete")

st.title("⏪ Historical Strategy Simulation & Backtesting")
st.caption("Event-driven historical simulation with strict lookahead prevention, next-bar execution, and realistic transaction friction.")

render_academic_disclaimer()

# --- Simulation Controls & Strategy Configuration ---
with st.expander("⚙️ Backtest Configuration & Strategy Parameters", expanded=True):
    col_asset, col_strat = st.columns([1, 1])

    with col_asset:
        selected_ticker = st.selectbox(
            "Target Equity",
            options=list(config.DEFAULT_EQUITIES.keys()),
            format_func=lambda s: f"{s} — {config.DEFAULT_EQUITIES[s].name} ({config.DEFAULT_EQUITIES[s].sector})",
            index=0,
        )

        initial_capital = st.number_input(
            "Initial Starting Capital (₹)",
            min_value=10_000.0,
            max_value=10_000_000.0,
            value=100_000.0,
            step=10_000.0,
            format="%.2f",
        )

        exec_timing = st.selectbox(
            "Execution Timing",
            options=["next_bar_open", "next_bar_close"],
            format_func=lambda x: "Next Bar Open (Realistic EOD Signal -> Next Day Market Open)" if x == "next_bar_open" else "Next Bar Close",
            index=0,
            help="Signals generated at bar t are filled strictly at bar t+1, preventing look-ahead bias.",
        )

    with col_strat:
        strategy_type = st.selectbox(
            "Trading Rule Strategy",
            options=["Moving Average Crossover (Trend-Following)", "RSI Mean Reversion"],
            index=0,
        )

        if strategy_type == "Moving Average Crossover (Trend-Following)":
            c_f, c_s = st.columns(2)
            with c_f:
                fast_sma = st.slider("Fast SMA Window", min_value=5, max_value=50, value=20, step=1)
            with c_s:
                slow_sma = st.slider("Slow SMA Window", min_value=20, max_value=200, value=50, step=5)
            strategy = MACrossoverStrategy(fast_window=fast_sma, slow_window=slow_sma)
        else:
            c_r1, c_r2, c_r3 = st.columns(3)
            with c_r1:
                rsi_period = st.slider("RSI Period", min_value=7, max_value=28, value=14, step=1)
            with c_r2:
                rsi_oversold = st.slider("Oversold Buy Threshold", min_value=15, max_value=45, value=30, step=1)
            with c_r3:
                rsi_exit = st.slider("Exit Threshold", min_value=45, max_value=80, value=55, step=1)
            strategy = RSIMeanReversionStrategy(period=rsi_period, oversold=float(rsi_oversold), exit_threshold=float(rsi_exit))

    st.markdown("##### Frictional Costs & Market Impact")
    c_b, c_tax, c_slip = st.columns(3)
    with c_b:
        brokerage_pct = st.number_input("Brokerage Fee (%)", min_value=0.0, max_value=1.0, value=0.05, step=0.01) / 100.0
    with c_tax:
        taxes_pct = st.number_input("Statutory Taxes & Exchange Fees (%)", min_value=0.0, max_value=1.0, value=0.05, step=0.01) / 100.0
    with c_slip:
        slippage_pct = st.number_input("Execution Slippage (%)", min_value=0.0, max_value=1.0, value=0.05, step=0.01) / 100.0

# Initialize Engine Config
bt_config = BacktestConfig(
    initial_capital=initial_capital,
    brokerage_pct=brokerage_pct,
    taxes_fees_pct=taxes_pct,
    slippage_pct=slippage_pct,
    execution_timing=exec_timing,
    benchmark_symbol="^NSEI",
)

# Load Market Data
asset_df = load_cached_stock_data(selected_ticker)
benchmark_df = load_cached_stock_data("^NSEI")

if asset_df is None or asset_df.empty or len(asset_df) < 30:
    st.error(
        f"⚠️ **Insufficient Historical Data for `{selected_ticker}`**\n\n"
        "The backtesting simulation requires at least 30 verified daily sessions. "
        "Either market data has not been ingested yet or the provider returned 0 records."
    )
else:
    engine = BacktestEngine(bt_config)
    result = engine.run(
        strategy=strategy,
        asset_df=asset_df,
        symbol=selected_ticker,
        benchmark_df=benchmark_df,
    )

    st.markdown("---")

    # --- KPI Performance Cards ---
    st.subheader(f"Simulation Results: {selected_ticker} — {result.strategy_name}")
    st.caption(f"Analysis Period: {result.start_date} to {result.end_date} ({result.trading_days:,} trading sessions)")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Final Strategy Equity",
        f"₹ {result.final_portfolio_value:,.2f}",
        delta=f"{result.cumulative_return_pct:+.2f}% Return",
    )
    k2.metric(
        "Buy & Hold Return",
        f"{result.buy_and_hold_return_pct:+.2f}%",
        delta=f"Diff: {result.cumulative_return_pct - result.buy_and_hold_return_pct:+.2f}%",
        delta_color="normal",
    )
    k3.metric(
        "NIFTY 50 Benchmark",
        f"{result.benchmark_return_pct:+.2f}%",
        delta=f"Alpha: {result.cumulative_return_pct - result.benchmark_return_pct:+.2f}%",
        delta_color="normal",
    )
    ann_ret_str = f"{result.annualized_return_pct:.2f}%" if result.annualized_return_pct is not None else "N/A (<6 mo)"
    k4.metric(
        "Annualized Return (CAGR)",
        ann_ret_str,
        delta=f"Vol: {result.annualized_volatility_pct:.2f}%",
        delta_color="off",
    )

    k5, k6, k7, k8 = st.columns(4)
    k5.metric("Sharpe Ratio", f"{result.sharpe_ratio:.2f}", delta=f"Sortino: {result.sortino_ratio:.2f}", delta_color="off")
    k6.metric("Maximum Drawdown", f"{result.max_drawdown_pct:.2f}%", delta=f"{result.max_drawdown_duration_bars} bars", delta_color="inverse")
    k7.metric("Win Rate", f"{result.win_rate_pct:.1f}%", delta=f"{result.winning_trades}W / {result.losing_trades}L of {result.total_trades} trades")
    k8.metric("Frictional Costs Paid", f"₹ {result.total_transaction_costs:,.2f}", delta=f"Turnover: {result.turnover_ratio:.1f}x", delta_color="inverse")

    st.markdown("---")

    # --- Equity Curve Visualization ---
    st.subheader("📈 Comparative Equity Growth (Normalized to Initial Capital)")
    st.caption("Strategy equity curve incorporating all brokerage fees, exchange charges, and slippage vs Buy & Hold and NIFTY 50.")

    eq_df = result.equity_curve.copy()
    eq_df["Date"] = pd.to_datetime(eq_df["Date"])
    plot_equity = eq_df.set_index("Date")[["Portfolio_Value", "Buy_And_Hold_Value", "Benchmark_Value"]].rename(
        columns={
            "Portfolio_Value": f"Strategy ({result.strategy_name})",
            "Buy_And_Hold_Value": f"Buy & Hold ({selected_ticker})",
            "Benchmark_Value": "NIFTY 50 Index (^NSEI)",
        }
    )
    st.line_chart(plot_equity, use_container_width=True)

    # Underwater Drawdown Curve
    with st.expander("🌊 View Underwater Drawdown Comparison", expanded=False):
        dd_data = eq_df.set_index("Date")[["Drawdown_Pct"]].rename(columns={"Drawdown_Pct": "Strategy Drawdown (%)"})
        st.line_chart(dd_data, use_container_width=True)

    # --- Trade Log & Analytics ---
    st.subheader(f"📋 Trade Execution Log ({result.total_trades} Completed Trades)")

    if result.total_trades == 0:
        st.info("No trades were executed during this lookback window under the selected parameters.")
    else:
        trade_records = []
        for t in result.trades:
            trade_records.append({
                "Trade #": t.trade_id,
                "Entry Date": t.entry_date,
                "Entry (₹)": f"{t.entry_price_executed:,.2f}",
                "Exit Date": t.exit_date,
                "Exit (₹)": f"{t.exit_price_executed:,.2f}",
                "Shares": f"{t.shares:,}",
                "Holding (Bars)": t.holding_period_bars,
                "Costs (₹)": f"{t.total_costs:,.2f}",
                "Net PnL (₹)": f"{t.net_pnl:+,.2f}",
                "Return (%)": f"{t.net_return_pct:+.2f}%",
                "Outcome": "PROFIT" if t.net_pnl > 0 else "LOSS",
            })

        st.dataframe(pd.DataFrame(trade_records), use_container_width=True, hide_index=True)

    # --- Reproducibility & Export ---
    st.markdown("---")
    c_save, c_info = st.columns([1, 3])
    with c_save:
        if st.button("💾 Save Backtest Run for Academic Audit", use_container_width=True):
            saved_path = result.save()
            st.success(f"Audit log saved: `{saved_path.name}`")
    with c_info:
        st.caption(
            "Academic Reproducibility: All simulation runs serialize full parameter sets, slippage models, "
            "and realized trade logs to the audit repository (`reports/backtests/`)."
        )
