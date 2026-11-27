"""
StockVision AI — Page 10: Reports and Data Quality
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.
"""

from __future__ import annotations

import json
from pathlib import Path
import streamlit as st
import pandas as pd

import config
from src.data.pipeline import DataPipeline
from src.utils.report_generator import ReportGenerator
from src.utils.ui_helpers import (
    apply_custom_theme,
    render_academic_disclaimer,
    render_sidebar_header_and_footer,
    load_cached_inventory,
)

st.set_page_config(
    page_title=f"{config.PROJECT_TITLE} — Reports & Data Quality",
    page_icon="📑",
    layout="wide",
)

apply_custom_theme()
render_sidebar_header_and_footer(active_phase="Phase K Complete")

st.title("📑 Academic Reports, Exports & Data Governance")
st.caption("Generate publication-grade PDF research dossiers, export tabular benchmarks, and audit time-series integrity.")

render_academic_disclaimer()

# --- 1. Academic PDF Dossier Generator ---
st.subheader("🎓 Academic Research Dossier (PDF Export)")
st.caption("Produces an auditable multi-section PDF document containing asset profile, model benchmark, conformal intervals, and risk analytics.")

c_pdf1, c_pdf2, c_pdf3 = st.columns([2, 1, 1])
with c_pdf1:
    pdf_ticker = st.selectbox(
        "Select Target Equity for Research Dossier",
        options=list(config.DEFAULT_EQUITIES.keys()),
        format_func=lambda s: f"{s} — {config.DEFAULT_EQUITIES[s].name} ({config.DEFAULT_EQUITIES[s].sector})",
        index=0,
    )
with c_pdf2:
    pdf_horizon = st.selectbox("Forecast Horizon", options=[1, 5, 20], format_func=lambda h: f"{h} Trading Day{'s' if h > 1 else ''}")
with c_pdf3:
    st.write("")
    st.write("")
    generate_pdf_btn = st.button("📄 Generate PDF Dossier", use_container_width=True)

if generate_pdf_btn:
    with st.spinner(f"Compiling academic PDF dossier for {pdf_ticker} ({pdf_horizon}d horizon)..."):
        try:
            pdf_bytes = ReportGenerator.generate_stock_pdf(ticker=pdf_ticker, horizon=pdf_horizon)
            st.success(f"Dossier successfully compiled for {pdf_ticker}!")
            st.download_button(
                label=f"📥 Download {pdf_ticker} Dossier (PDF)",
                data=pdf_bytes,
                file_name=f"StockVision_{pdf_ticker}_{pdf_horizon}d_Report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        except Exception as pe:
            st.error(f"Error compiling PDF: {pe}")

st.markdown("---")

# --- 2. Tabular Data & Benchmark CSV Exports ---
st.subheader("📊 Tabular CSV Exports for Research & Audits")
st.caption("Export structured market datasets, evaluation benchmark tables, and risk metrics.")

col_exp1, col_exp2, col_exp3 = st.columns(3)

with col_exp1:
    st.markdown("##### Ingestion & Quality Audit")
    inv_csv = ReportGenerator.export_inventory_csv()
    if inv_csv:
        st.download_button(
            label="📥 Export Dataset Inventory (CSV)",
            data=inv_csv.encode("utf-8"),
            file_name="stockvision_dataset_inventory.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.info("Inventory data unavailable.")

with col_exp2:
    st.markdown("##### Model Evaluation Benchmark")
    bm_csv = ReportGenerator.export_model_benchmark_csv()
    if bm_csv:
        st.download_button(
            label="📥 Export Model Benchmarks (CSV)",
            data=bm_csv.encode("utf-8"),
            file_name="stockvision_model_benchmarks.csv",
            mime="text/csv",
            use_container_width=True,
        )
    else:
        st.info("Benchmark data unavailable.")

with col_exp3:
    st.markdown("##### Evaluation Report Audit")
    eval_rep_path = config.REPORTS_DIR / "model_evaluation_report.json"
    if eval_rep_path.exists():
        with open(eval_rep_path, "r", encoding="utf-8") as erf:
            eval_rep_json = erf.read()
        st.download_button(
            label="📥 Export Full Evaluation (JSON)",
            data=eval_rep_json,
            file_name="model_evaluation_report.json",
            mime="application/json",
            use_container_width=True,
        )

st.markdown("---")

# --- 3. Pipeline Ingestion & Quality Controls ---
st.subheader("Data Pipeline Controller & Integrity Verification")
col_ctrl1, col_ctrl2 = st.columns([1, 3])

with col_ctrl1:
    trigger_refresh = st.button("🔄 Trigger Ingestion / Refresh", use_container_width=True)

with col_ctrl2:
    st.caption(
        "Fetches the configured NSE equities and benchmarks via the yfinance adapter. "
        "Enforces chronological sorting, boundary validation, and eliminates synthetic data."
    )

if trigger_refresh:
    with st.spinner("Executing market data ingestion and validation pipeline..."):
        pipeline = DataPipeline()
        results = pipeline.download_universe(force_refresh=True)
        st.cache_data.clear()
        st.success("Ingestion cycle complete! Metadata and quality reports refreshed.")

inventory = load_cached_inventory()

if inventory:
    total_symbols = len(inventory)
    success_symbols = sum(1 for item in inventory if item["status"] == "SUCCESS")
    total_rows = sum(item["row_count"] for item in inventory)
    
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric("Monitored Symbols", f"{total_symbols}")
    m_col2.metric("Available Datasets", f"{success_symbols} / {total_symbols}")
    m_col3.metric("Total Ingested Rows", f"{total_rows:,}")
    m_col4.metric("Provider", "yfinance (Yahoo Finance)")

    st.markdown("#### Ingestion Quality Audit Trail")
    display_rows = []
    for item in inventory:
        issues = "; ".join(item.get("validation_issues", [])) if item.get("validation_issues") else "None (Clean)"
        if item.get("error_message"):
            issues = item["error_message"]
        display_rows.append({
            "Symbol": item["symbol"],
            "Status": item["status"],
            "First Date": item.get("start_date") or "—",
            "Last Date": item.get("end_date") or "—",
            "Row Count": item.get("row_count", 0),
            "Provider": item.get("provider", "yfinance"),
            "Retrieval UTC": item.get("retrieval_timestamp", "—")[:19] if item.get("retrieval_timestamp") else "—",
            "Audit Notes": issues,
        })
    inventory_df = pd.DataFrame(display_rows)
    st.dataframe(inventory_df, use_container_width=True, hide_index=True)

st.markdown("---")

# --- 4. Data Dictionary Viewer ---
st.subheader("Data Dictionary & Dataset Card")
dict_file = config.METADATA_DIR / "data_dictionary.md"
if dict_file.exists():
    with open(dict_file, "r", encoding="utf-8") as f:
        st.markdown(f.read())
