"""
StockVision AI — Page 3: Technical Analysis Studio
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
    load_cached_features,
)

st.set_page_config(
    page_title=f"{config.PROJECT_TITLE} — Technical Analysis",
    page_icon="📈",
    layout="wide",
)

apply_custom_theme()
render_sidebar_header_and_footer(active_phase="Phase G Complete")

st.title("📈 Technical Indicator & Feature Studio")
st.caption("Inspect mathematically validated technical indicators with zero lookahead bias.")

render_academic_disclaimer()

# Available feature files
feature_files = list(config.PROCESSED_DATA_DIR.glob("*_features.csv"))

if not feature_files:
    st.error(
        "⚠️ **No engineered feature files found.**\n\n"
        "Feature tables have not been generated yet. Please ensure Phase B data collection has completed."
    )
else:
    available_symbols = [f.name.replace("_features.csv", "").replace("_", ".") for f in feature_files]
    
    selected_symbol = st.selectbox(
        "Select Stock for Technical Inspection",
        options=available_symbols,
        format_func=lambda s: f"{s} — {config.DEFAULT_EQUITIES[s].name if s in config.DEFAULT_EQUITIES else s}",
    )

    df = load_cached_features(selected_symbol)

    if df is None or df.empty:
        st.error(f"Failed to load feature matrix for `{selected_symbol}`.")
    else:
        min_date = df["Date"].min().date()
        max_date = df["Date"].max().date()

        # Top Filter Row
        col_f1, col_f2, col_f3 = st.columns([2, 2, 1])
        with col_f1:
            start_date = st.date_input(
                "Start Date",
                min_value=min_date,
                max_value=max_date,
                value=max(min_date, pd.to_datetime("2024-01-01").date()),
            )
        with col_f2:
            end_date = st.date_input("End Date", min_value=min_date, max_value=max_date, value=max_date)
        with col_f3:
            st.metric("Total History", f"{len(df):,} sessions")

        # Filter data
        mask = (df["Date"].dt.date >= start_date) & (df["Date"].dt.date <= end_date)
        plot_df = df.loc[mask].copy().sort_values(by="Date", ascending=True)

        if plot_df.empty:
            st.warning("No data points available in the selected date window.")
        else:
            # Latest Metric Snapshot
            latest_row = plot_df.iloc[-1]
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Adj Close", f"₹ {latest_row['Adj_Close']:,.2f}")
            m2.metric("RSI (14)", f"{latest_row['RSI_14']:.1f}")
            m3.metric("MACD Line", f"{latest_row['MACD_line']:.2f}")
            m4.metric("ATR (14)", f"₹ {latest_row['ATR_14']:.2f}")
            bw = latest_row.get("BB_bandwidth_20", 0.0)
            m5.metric("Bollinger Bandwidth", f"{bw * 100:.2f}%")

            st.markdown("---")

            # Tabbed Indicator Visualizations
            tab_trend, tab_bb, tab_rsi, tab_macd, tab_vol, tab_volm, tab_raw = st.tabs([
                "Trend (SMA & EMA)",
                "Bollinger Bands",
                "RSI (14)",
                "MACD Oscillator",
                "Volatility & ATR",
                "Volume Indicators",
                "Feature Data Matrix",
            ])

            with tab_trend:
                st.subheader("Price & Moving Averages (SMA 20, 50, 200 & EMA 12, 26)")
                trend_cols = ["Adj_Close", "SMA_20", "SMA_50", "SMA_200", "EMA_12", "EMA_26"]
                available_trend = [c for c in trend_cols if c in plot_df.columns]
                chart_data = plot_df.set_index("Date")[available_trend].dropna(how="all")
                st.line_chart(chart_data, use_container_width=True)
                st.caption("All moving averages are computed with `center=False` to strictly prevent lookahead leakage.")

            with tab_bb:
                st.subheader("Bollinger Bands (20-day, 2 Standard Deviations)")
                bb_cols = ["Adj_Close", "BB_upper_20", "BB_middle_20", "BB_lower_20"]
                available_bb = [c for c in bb_cols if c in plot_df.columns]
                bb_data = plot_df.set_index("Date")[available_bb].dropna(how="all")
                st.line_chart(bb_data, use_container_width=True)
                st.caption("Bollinger Bands envelope: Middle Band = 20-day SMA, Upper/Lower = Middle ± 2 * 20-day rolling std.")

            with tab_rsi:
                st.subheader("Relative Strength Index (RSI 14)")
                rsi_data = plot_df.set_index("Date")[["RSI_14"]].dropna()
                st.line_chart(rsi_data, use_container_width=True)
                st.caption("Standard Wilder 14-period RSI: Overbought threshold at 70, Oversold threshold at 30.")

            with tab_macd:
                st.subheader("Moving Average Convergence Divergence (MACD 12, 26, 9)")
                macd_cols = ["MACD_line", "MACD_signal", "MACD_hist"]
                available_macd = [c for c in macd_cols if c in plot_df.columns]
                macd_data = plot_df.set_index("Date")[available_macd].dropna()
                st.line_chart(macd_data, use_container_width=True)
                st.caption("MACD Line = EMA(12) - EMA(26); Signal Line = EMA(9) of MACD Line; Histogram = MACD - Signal.")

            with tab_vol:
                st.subheader("Average True Range (ATR 14) & Rolling Volatility")
                v_col1, v_col2 = st.columns(2)
                with v_col1:
                    st.caption("ATR 14 (Absolute Volatility in INR ₹)")
                    st.line_chart(plot_df.set_index("Date")[["ATR_14"]].dropna(), use_container_width=True)
                with v_col2:
                    st.caption("20-Day Rolling Return Volatility")
                    st.line_chart(plot_df.set_index("Date")[["rolling_std_20"]].dropna(), use_container_width=True)

            with tab_volm:
                st.subheader("Volume Dynamics & Volume Moving Average")
                v_cols = ["Volume", "volume_sma_20"]
                available_volm = [c for c in v_cols if c in plot_df.columns]
                st.line_chart(plot_df.set_index("Date")[available_volm].dropna(), use_container_width=True)
                if "volume_ratio_20" in plot_df.columns:
                    st.caption("Volume Ratio (Current Volume / 20-day Average Volume)")
                    st.line_chart(plot_df.set_index("Date")[["volume_ratio_20"]].dropna(), use_container_width=True)

            with tab_raw:
                st.subheader(f"Engineered Feature Matrix ({len(plot_df)} rows × {len(plot_df.columns)} columns)")
                st.dataframe(plot_df.sort_values(by="Date", ascending=False), use_container_width=True, hide_index=True)
                
                csv_bytes = plot_df.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label=f"📥 Download {selected_symbol} Feature Matrix (CSV)",
                    data=csv_bytes,
                    file_name=f"{selected_symbol}_engineered_features.csv",
                    mime="text/csv",
                )

            st.markdown("---")

            # Feature Dictionary Viewer
            st.subheader("Feature Engineering Dictionary")
            dict_path = config.METADATA_DIR / "feature_dictionary.md"
            if dict_path.exists():
                with open(dict_path, "r", encoding="utf-8") as f:
                    st.markdown(f.read())
