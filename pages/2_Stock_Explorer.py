"""
StockVision AI — Page 2: Stock Explorer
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
)

st.set_page_config(
    page_title=f"{config.PROJECT_TITLE} — Stock Explorer",
    page_icon="🔍",
    layout="wide",
)

apply_custom_theme()
render_sidebar_header_and_footer(active_phase="Phase G Complete")

st.title("🔍 Historical Market Data Explorer")
st.caption("Inspect, filter, and audit verified daily OHLCV historical time-series datasets.")

render_academic_disclaimer()

# Build symbol choices combining equities and benchmarks
all_symbols = list(config.DEFAULT_EQUITIES.keys()) + list(config.DEFAULT_BENCHMARKS.keys())


def format_symbol(sym: str) -> str:
    if sym in config.DEFAULT_EQUITIES:
        return f"{sym} — {config.DEFAULT_EQUITIES[sym].name} ({config.DEFAULT_EQUITIES[sym].sector})"
    elif sym in config.DEFAULT_BENCHMARKS:
        return f"{sym} — {config.DEFAULT_BENCHMARKS[sym].name} ({config.DEFAULT_BENCHMARKS[sym].category})"
    return sym


selected_ticker = st.selectbox(
    "Select Monitored Asset",
    options=all_symbols,
    format_func=format_symbol,
)

df = load_cached_stock_data(selected_ticker)

if df is None or df.empty:
    st.error(
        f"⚠️ **No historical data available for `{selected_ticker}`.**\n\n"
        "Either the ingestion pipeline has not run yet, or the upstream provider returned 0 records "
        "(e.g. quote delisted or HTTP 404 from Yahoo Finance).\n\n"
        "Review the **Reports & Quality** page to audit data ingestion results."
    )
else:
    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()
    
    # Asset Summary Info
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Available Records", f"{len(df):,} sessions")
    col2.metric("Date Range", f"{min_date} to {max_date}")
    latest_adj = float(df["Adj_Close"].iloc[-1])
    col3.metric("Latest Adj Close", f"₹ {latest_adj:,.2f}")
    latest_vol = int(df["Volume"].iloc[-1])
    col4.metric("Latest Volume", f"{latest_vol:,}")

    st.markdown("---")

    # Date Range & Price Basis Filters
    f_col1, f_col2, f_col3 = st.columns([2, 2, 1])
    with f_col1:
        start_filter = st.date_input(
            "Start Date",
            min_value=min_date,
            max_value=max_date,
            value=max(min_date, pd.to_datetime("2023-01-01").date()),
        )
    with f_col2:
        end_filter = st.date_input(
            "End Date",
            min_value=min_date,
            max_value=max_date,
            value=max_date,
        )
    with f_col3:
        price_col = st.radio("Price Metric", ["Adj_Close", "Close"], index=0)

    # Filter dataframe
    mask = (df["Date"].dt.date >= start_filter) & (df["Date"].dt.date <= end_filter)
    filtered_df = df.loc[mask].copy().sort_values(by="Date", ascending=True)

    if filtered_df.empty:
        st.warning("No records found for the selected date window.")
    else:
        st.subheader(f"Historical Price & Volume Chart ({len(filtered_df):,} sessions)")
        
        # Line chart of selected price metric
        chart_data = filtered_df.set_index("Date")[[price_col]].rename(
            columns={price_col: f"{selected_ticker} ({price_col})"}
        )
        st.line_chart(chart_data, use_container_width=True)

        # Volume Chart
        if "Volume" in filtered_df.columns and filtered_df["Volume"].sum() > 0:
            st.caption(f"Daily Trading Volume ({selected_ticker})")
            vol_chart = filtered_df.set_index("Date")[["Volume"]]
            st.bar_chart(vol_chart, use_container_width=True)

        st.markdown("---")

        # Descriptive Statistics
        st.subheader("Descriptive Summary Statistics")
        desc_cols = ["Open", "High", "Low", "Close", "Adj_Close", "Volume"]
        available_desc_cols = [c for c in desc_cols if c in filtered_df.columns]
        desc_df = filtered_df[available_desc_cols].describe().T
        desc_df.columns = ["Count", "Mean", "Std Dev", "Min", "25%", "50% (Median)", "75%", "Max"]
        st.dataframe(desc_df.style.format("{:,.2f}"), use_container_width=True)

        st.markdown("---")

        # Display OHLCV Table
        st.subheader(f"OHLCV Historical Records ({len(filtered_df):,} sessions)")
        display_cols = ["Date", "Open", "High", "Low", "Close", "Adj_Close", "Volume"]
        if "Dividends" in filtered_df.columns:
            display_cols.append("Dividends")
        if "Stock_Splits" in filtered_df.columns:
            display_cols.append("Stock_Splits")
            
        display_df = filtered_df[display_cols].copy()
        display_df["Date"] = display_df["Date"].dt.strftime("%Y-%m-%d")
        
        st.dataframe(
            display_df.sort_values(by="Date", ascending=False),
            use_container_width=True,
            hide_index=True,
        )

        # Download CSV
        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label=f"📥 Download {selected_ticker} Data (CSV)",
            data=csv_bytes,
            file_name=f"{selected_ticker}_historical_data.csv",
            mime="text/csv",
        )
