"""
StockVision AI — Page 1: Overview Dashboard
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np

import config
from src.utils.ui_helpers import (
    apply_custom_theme,
    render_academic_disclaimer,
    render_sidebar_header_and_footer,
    load_cached_stock_data,
    load_cached_eval_results,
    compute_quote_summary,
)

st.set_page_config(
    page_title=f"{config.PROJECT_TITLE} — Overview",
    page_icon="📊",
    layout="wide",
)

apply_custom_theme()
render_sidebar_header_and_footer(active_phase="Phase G Complete")

st.title("📊 Executive Market Overview & Watchlist")
st.caption("Verified market closing prices, benchmark context, and validated model performance.")

render_academic_disclaimer()

# --- Section 1: Benchmark Snapshot ---
st.markdown("### 🌐 Market Benchmarks")
bm_col1, bm_col2, bm_col3 = st.columns(3)

benchmarks = [
    ("^NSEI", "NIFTY 50", bm_col1),
    ("^BSESN", "S&P BSE SENSEX", bm_col2),
    ("^INDIAVIX", "India VIX (Volatility)", bm_col3),
]

for sym, label, col in benchmarks:
    summary = compute_quote_summary(sym)
    with col:
        if summary["is_available"] and summary["latest_price"] is not None:
            price_str = f"{summary['latest_price']:,.2f}"
            delta_str = f"{summary['change_inr']:+,.2f} ({summary['change_pct']:+.2f}%)" if summary['change_inr'] is not None else "—"
            st.metric(
                label=f"{label} (`{sym}`)",
                value=price_str,
                delta=delta_str,
            )
            st.caption(f"Verified As Of: {summary['latest_date']} ({summary['row_count']:,} sessions)")
        else:
            st.metric(label=f"{label} (`{sym}`)", value="—", delta="Not Available")
            st.caption("0 records collected from provider")

st.markdown("---")

# --- Section 2: Selected Stock Deep Dive ---
st.markdown("### 🏢 Selected Asset Deep Dive")

equity_options = list(config.DEFAULT_EQUITIES.keys())
selected_symbol = st.selectbox(
    "Select Configured Equity",
    options=equity_options,
    format_func=lambda s: f"{s} — {config.DEFAULT_EQUITIES[s].name} ({config.DEFAULT_EQUITIES[s].sector})",
    index=0,
)

stock_summary = compute_quote_summary(selected_symbol)

if not stock_summary["is_available"]:
    st.error(
        f"⚠️ **Asset Data Status: Unavailable for `{selected_symbol}`**\n\n"
        f"• **Reason:** Provider returned 0 records (e.g. symbol delisted or HTTP 404 from Yahoo Finance).\n"
        f"• **Governance Standard:** In accordance with academic integrity guidelines, zero synthetic "
        f"or placeholder prices are generated for missing assets."
    )
else:
    # 4 Key Metric Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        price_val = stock_summary["latest_price"]
        delta_val = f"{stock_summary['change_inr']:+,.2f} ({stock_summary['change_pct']:+.2f}%)" if stock_summary['change_inr'] is not None else None
        st.metric("Latest Verified Close", f"₹ {price_val:,.2f}", delta=delta_val)
    with k2:
        high_52 = stock_summary["high_52w"]
        low_52 = stock_summary["low_52w"]
        st.metric("52-Week High / Low", f"₹ {high_52:,.2f}", delta=f"Low: ₹ {low_52:,.2f}", delta_color="off")
    with k3:
        vol = stock_summary["latest_volume"]
        avg_v = stock_summary["avg_volume_20"]
        avg_str = f"Avg (20d): {int(avg_v):,}" if avg_v else "—"
        st.metric("Latest Session Volume", f"{vol:,}", delta=avg_str, delta_color="off")
    with k4:
        st.metric("Data Cutoff Date", stock_summary["latest_date"], delta=f"{stock_summary['row_count']:,} Total Sessions", delta_color="off")

    # Timeframe Selector & Chart
    st.markdown("#### Historical Price Trend & Moving Averages")
    
    timeframe = st.radio(
        "Timeframe Window",
        options=["3 Months", "6 Months", "1 Year", "3 Years", "5 Years", "All History"],
        index=2,
        horizontal=True,
    )

    df_stock = load_cached_stock_data(selected_symbol)
    if df_stock is not None and not df_stock.empty:
        max_dt = df_stock["Date"].max()
        days_map = {
            "3 Months": 90,
            "6 Months": 180,
            "1 Year": 365,
            "3 Years": 365 * 3,
            "5 Years": 365 * 5,
        }
        if timeframe in days_map:
            cutoff_dt = max_dt - pd.Timedelta(days=days_map[timeframe])
            chart_df = df_stock[df_stock["Date"] >= cutoff_dt].copy()
        else:
            chart_df = df_stock.copy()

        # Compute rolling indicators for visualization
        chart_df["SMA 20"] = chart_df["Adj_Close"].rolling(20, min_periods=1).mean()
        chart_df["SMA 50"] = chart_df["Adj_Close"].rolling(50, min_periods=1).mean()

        plot_data = chart_df.set_index("Date")[["Adj_Close", "SMA 20", "SMA 50"]].rename(
            columns={"Adj_Close": f"{selected_symbol} Close (₹)"}
        )
        st.line_chart(plot_data, use_container_width=True)
        st.caption("Moving averages computed with `center=False` strictly preventing lookahead bias.")

    # Latest Model Run & Evaluation Snapshot
    eval_data = load_cached_eval_results()
    stock_eval = eval_data.get(selected_symbol, {})

    if stock_eval:
        st.markdown("#### 🧠 Validated Machine Learning Models Snapshot")
        m_col1, m_col2, m_col3 = st.columns(3)
        for idx, (h_key, h_col) in enumerate([("1d", m_col1), ("5d", m_col2), ("20d", m_col3)]):
            h_info = stock_eval.get(h_key, {})
            with h_col:
                best_algo = h_info.get("selected_best_model", "—")
                val_mae = h_info.get("best_validation_mae", np.nan)
                test_mae = h_info.get("models", {}).get(best_algo, {}).get("test", {}).get("mae", np.nan)
                st.info(
                    f"**{h_key.upper()} Horizon Selected Model:** `{best_algo}`\n\n"
                    f"• **Val MAE:** ₹ {val_mae:.2f}\n"
                    f"• **Test MAE:** ₹ {test_mae:.2f}\n"
                    f"• *Rule: Lowest Validation Error*"
                )

st.markdown("---")

# --- Section 3: Universe Watchlist Table ---
st.markdown("### 📋 Monitored Equities Watchlist")
watchlist_rows = []

for sym, info in config.DEFAULT_EQUITIES.items():
    s = compute_quote_summary(sym)
    price_cell = f"₹ {s['latest_price']:,.2f}" if s["latest_price"] is not None else "—"
    chg_cell = f"{s['change_pct']:+.2f}%" if s["change_pct"] is not None else "—"
    high_cell = f"₹ {s['high_52w']:,.2f}" if s["high_52w"] is not None else "—"
    low_cell = f"₹ {s['low_52w']:,.2f}" if s["low_52w"] is not None else "—"
    
    watchlist_rows.append({
        "Ticker": sym,
        "Company Name": info.name,
        "Sector": info.sector,
        "Latest Close": price_cell,
        "1-Day Change": chg_cell,
        "52W High": high_cell,
        "52W Low": low_cell,
        "History Sessions": f"{s['row_count']:,}",
        "Data Status": "Active" if s["is_available"] else "Unavailable (Delisted/404)",
    })

st.dataframe(pd.DataFrame(watchlist_rows), use_container_width=True, hide_index=True)

st.markdown("---")

# --- Section 4: Data Freshness & Pipeline Governance ---
st.markdown("### 🛡️ Data Governance & Audit Trail")
g_col1, g_col2 = st.columns(2)
with g_col1:
    st.markdown(
        "• **Source Provider:** `yfinance` (Yahoo Finance historical API)\n"
        "• **Time-Series Integrity:** Strict chronological sorting, no forward leakage, uncentered rolling windows (`center=False`).\n"
        "• **Model Selection:** Lowest validation MAE on identical 15% validation split; final 15% test split untouched until evaluation."
    )
with g_col2:
    st.markdown(
        "• **Zero Synthetic Data:** All presented metrics are computed directly from real verified market sessions.\n"
        "• **Multi-Horizon Targets:** 1 trading day (~1 calendar day), 5 trading days (~1 calendar week), 20 trading days (~1 month).\n"
        "• **Academic Scope:** Project developed for final-year university review; not intended for real-money execution."
    )
