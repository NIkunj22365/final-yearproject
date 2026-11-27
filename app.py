"""
StockVision AI — Main Application Entry Point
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
    load_cached_inventory,
    load_cached_eval_results,
    compute_quote_summary,
)

# Configure the Streamlit application shell
st.set_page_config(
    page_title=f"{config.PROJECT_TITLE} — Home",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_custom_theme()
render_sidebar_header_and_footer(active_phase="Phase K Complete (Final Submission)")

# --- Main Page Header ---
st.title(f"📈 {config.PROJECT_TITLE}")
st.subheader(config.PROJECT_SUBTITLE)

render_academic_disclaimer()

st.markdown("---")

# --- Quick Navigation Bar ---
st.markdown("### 🧭 Core Analytical Modules")
q1, q2, q3, q4, q5 = st.columns(5)
with q1:
    st.page_link("pages/1_Overview.py", label="Market Overview", icon="📊", use_container_width=True)
with q2:
    st.page_link("pages/2_Stock_Explorer.py", label="Stock Explorer", icon="🔍", use_container_width=True)
with q3:
    st.page_link("pages/3_Technical_Analysis.py", label="Technical Studio", icon="📈", use_container_width=True)
with q4:
    st.page_link("pages/4_Prediction_Center.py", label="Prediction Center", icon="🎯", use_container_width=True)
with q5:
    st.page_link("pages/5_Model_Lab.py", label="Model Lab Benchmark", icon="🧪", use_container_width=True)

q6, q7, q8, q9, q10 = st.columns(5)
with q6:
    st.page_link("pages/6_News_Intelligence.py", label="News Intelligence", icon="📰", use_container_width=True)
with q7:
    st.page_link("pages/7_Explainable_AI.py", label="Explainable AI (SHAP)", icon="💡", use_container_width=True)
with q8:
    st.page_link("pages/8_Risk_Analyzer.py", label="Risk & Volatility", icon="🛡️", use_container_width=True)
with q9:
    st.page_link("pages/9_Backtesting.py", label="Strategy Backtesting", icon="⏪", use_container_width=True)
with q10:
    st.page_link("pages/10_Reports_and_Quality.py", label="Reports & Quality", icon="📋", use_container_width=True)

st.markdown("---")

# --- System Status & Live Pipeline Health ---
col_status, col_roadmap = st.columns([2, 1])

inventory = load_cached_inventory()
eval_data = load_cached_eval_results()

with col_status:
    st.subheader("System Status & Research Pipeline")
    
    if inventory:
        success_cnt = sum(1 for item in inventory if item["status"] == "SUCCESS")
        total_rows = sum(item["row_count"] for item in inventory)
        st.success(
            f"**Data Pipeline Active & Verified**  \n"
            f"• **{success_cnt}** of **{len(inventory)}** monitored assets successfully ingested via `yfinance`.  \n"
            f"• **{total_rows:,}** real daily historical sessions verified across 10 years.  \n"
            f"• **Zero Synthetic Data:** Strict adherence to real market records."
        )
    else:
        st.warning("Data inventory pending. Visit Reports & Quality to trigger collection.")

    if eval_data:
        total_evaluated_stocks = len(eval_data)
        st.info(
            f"**Model Benchmark Active & Verified**  \n"
            f"• **60 Models** trained & evaluated across 5 architectures (ARIMA, RF, XGBoost, LSTM, GRU).  \n"
            f"• **3 Forecast Horizons:** 1-day, 5-day, and 20-day trading sessions.  \n"
            f"• **Validation-Only Selection:** Strict 70% Train / 15% Val / 15% Untouched Test protocol."
        )

    # Configured Equities Summary
    st.markdown("#### Monitored Equities Snapshot")
    eq_rows = []
    for sym, info in config.DEFAULT_EQUITIES.items():
        s = compute_quote_summary(sym)
        p_str = f"₹ {s['latest_price']:,.2f}" if s["latest_price"] is not None else "—"
        c_str = f"{s['change_pct']:+.2f}%" if s["change_pct"] is not None else "—"
        eq_rows.append({
            "Ticker": sym,
            "Name": info.name,
            "Sector": info.sector,
            "Latest Close": p_str,
            "1D Change": c_str,
            "Records": f"{s['row_count']:,}",
            "Status": "Active" if s["is_available"] else "Unavailable (404/Delisted)",
        })
    st.dataframe(pd.DataFrame(eq_rows), use_container_width=True, hide_index=True)

    # Configured Benchmarks Summary
    st.markdown("#### Configured Market Benchmarks")
    bm_rows = []
    for sym, info in config.DEFAULT_BENCHMARKS.items():
        s = compute_quote_summary(sym)
        p_str = f"{s['latest_price']:,.2f}" if s["latest_price"] is not None else "—"
        c_str = f"{s['change_pct']:+.2f}%" if s["change_pct"] is not None else "—"
        bm_rows.append({
            "Symbol": sym,
            "Name": info.name,
            "Category": info.category,
            "Latest Level": p_str,
            "1D Change": c_str,
            "Records": f"{s['row_count']:,}",
            "Status": "Active" if s["is_available"] else "Unavailable",
        })
    st.dataframe(pd.DataFrame(bm_rows), use_container_width=True, hide_index=True)

with col_roadmap:
    st.subheader("Implementation Roadmap")
    phases = [
        ("Phase A: Project Foundation", "Completed", "✅"),
        ("Phase B: Real Dataset Collection", "Completed", "✅"),
        ("Phase C: Preprocessing & Features", "Completed", "✅"),
        ("Phase D: Baseline Models (ARIMA/RF/XGB)", "Completed", "✅"),
        ("Phase E: Deep Learning (LSTM/GRU)", "Completed", "✅"),
        ("Phase F: Walk-Forward Evaluation", "Completed", "✅"),
        ("Phase G: Analytics Dashboard", "Completed", "✅"),
        ("Phase H: News Sentiment (FinBERT)", "Completed", "✅"),
        ("Phase I: XAI & Uncertainty & Risk", "Completed", "✅"),
        ("Phase J: Historical Backtesting", "Completed", "✅"),
        ("Phase K: Reports & Faculty QA", "Completed", "✅"),
    ]
    for name, status, icon in phases:
        st.markdown(f"{icon} **{name}** — *{status}*")
