"""
StockVision AI — Page 7: Explainable AI (XAI) with SHAP
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np

import config
from src.models.xai import TreeSHAPExplainer
from src.utils.ui_helpers import (
    apply_custom_theme,
    render_academic_disclaimer,
    render_sidebar_header_and_footer,
    load_cached_features,
    load_cached_model,
)

st.set_page_config(
    page_title=f"{config.PROJECT_TITLE} — Explainable AI",
    page_icon="💡",
    layout="wide",
)

apply_custom_theme()
render_sidebar_header_and_footer(active_phase="Phase I Complete")

st.title("💡 Explainable AI (XAI) with Tree SHAP")
st.caption("Interpret global feature importance and local forecast decision breakdowns using cooperative game theory.")

render_academic_disclaimer()

# Controls: Ticker, Horizon, Model
c1, c2, c3 = st.columns(3)

with c1:
    selected_ticker = st.selectbox(
        "Select Asset",
        options=["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS"],
        format_func=lambda s: f"{s} — {config.DEFAULT_EQUITIES[s].name if s in config.DEFAULT_EQUITIES else s}",
    )

with c2:
    selected_horizon = st.selectbox(
        "Forecast Horizon",
        options=[1, 5, 20],
        format_func=lambda h: f"{h} Trading Day{'s' if h > 1 else ''}",
    )

with c3:
    selected_model_type = st.selectbox(
        "Tree Ensemble Architecture",
        options=["RandomForest", "XGBoost"],
        help="Tree SHAP is mathematically formulated for tree ensembles. Autoregressive and recurrent neural models require distinct explanation frameworks.",
    )

# Load Model & Features
model, metadata, err = load_cached_model(selected_model_type, selected_ticker, selected_horizon)
features_df = load_cached_features(selected_ticker)

if err or model is None:
    st.error(f"⚠️ {err or 'Could not load model artifact.'}")
elif features_df is None or features_df.empty:
    st.error(f"⚠️ Feature matrix not found for `{selected_ticker}`.")
else:
    try:
        explainer = TreeSHAPExplainer(model)
        
        # --- Section 1: Global Feature Importance ---
        st.subheader("1. Global Feature Importance (Top Predictors)")
        st.caption(
            f"Mean absolute SHAP value across recent trading sessions for {selected_ticker} "
            f"({selected_model_type} — {selected_horizon}d target). Quantifies which signals drive price forecasts most strongly."
        )

        with st.spinner("Computing global Tree SHAP values across feature matrix..."):
            importance_df = explainer.get_global_importance(features_df, sample_size=150)

        top_15 = importance_df.head(15).copy()
        
        col_g1, col_g2 = st.columns([3, 2])
        with col_g1:
            chart_data = top_15.set_index("feature")[["mean_abs_shap"]].rename(
                columns={"mean_abs_shap": "Mean |SHAP Value| (₹ Impact)"}
            )
            st.bar_chart(chart_data, use_container_width=True)

        with col_g2:
            st.markdown("##### Top 15 Driving Features")
            disp_table = top_15[["feature", "mean_abs_shap", "relative_importance_pct"]].rename(
                columns={
                    "feature": "Feature",
                    "mean_abs_shap": "Impact (₹)",
                    "relative_importance_pct": "Share (%)",
                }
            )
            st.dataframe(disp_table, use_container_width=True, hide_index=True)

        st.markdown("---")

        # --- Section 2: Local Decision Breakdown (Single Forecast Waterfall) ---
        st.subheader("2. Local Forecast Breakdown (Additive Decision Attribution)")
        st.caption(
            "Deconstructs a specific day's point forecast starting from the baseline expected price E[f(X)]. "
            "Every positive contribution pushes the price upward; every negative contribution pulls it downward."
        )

        clean_history = features_df.dropna(subset=model.feature_cols).copy().sort_values(by="Date", ascending=True)
        recent_sessions = clean_history.tail(30).copy()
        date_options = recent_sessions["Date"].dt.strftime("%Y-%m-%d").tolist()

        c_d1, c_d2 = st.columns([2, 2])
        with c_d1:
            selected_date_str = st.selectbox(
                "Select Session to Explain",
                options=date_options[::-1],
                index=0,
                help="Defaults to latest historical session.",
            )

        target_row = clean_history[clean_history["Date"].dt.strftime("%Y-%m-%d") == selected_date_str].iloc[-1:]

        with st.spinner(f"Computing local Shapley values for {selected_date_str}..."):
            local_exp = explainer.explain_local_forecast(target_row)

        # KPI Summary Cards
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Expected Baseline Price E[f(X)]", f"₹ {local_exp['expected_base_price']:,.2f}")
        k2.metric("Upward Push (+SHAP)", f"+ ₹ {local_exp['positive_contributions_total']:,.2f}", delta="Bullish Forces")
        k3.metric("Downward Drag (-SHAP)", f"- ₹ {abs(local_exp['negative_contributions_total']):,.2f}", delta="Bearish Forces", delta_color="inverse")
        k4.metric(
            f"Final Point Forecast (+{selected_horizon}d)",
            f"₹ {local_exp['predicted_price']:,.2f}",
            delta=f"{local_exp['net_shap_adjustment']:+,.2f} Net Attribution",
        )

        st.markdown("---")

        # Top Contributions Table
        st.markdown(f"#### Feature Contributions for Session `{selected_date_str}`")
        
        contrib_rows = []
        for c in local_exp["top_contributions"][:15]:
            contrib_rows.append({
                "Feature Name": c["feature"],
                "Raw Value": f"{c['feature_value']:,.4f}",
                "Contribution (₹)": f"{c['shap_value']:+,.2f}",
                "Direction": "🟢 Upward Push" if c["shap_value"] >= 0 else "🔴 Downward Pull",
            })

        st.dataframe(pd.DataFrame(contrib_rows), use_container_width=True, hide_index=True)

        st.markdown("---")

        # Academic Viva Reference & Limitations
        st.subheader("📚 Academic Governance & Methodological Reference")
        with st.expander("Why Tree SHAP Does Not Prove Market Causation"):
            st.markdown(r"""
            ### Understanding Shapley Values in Financial Analytics
            1. **Theoretical Origin:**
               - SHAP (SHapley Additive exPlanations) is grounded in cooperative game theory (Lloyd Shapley, Nobel Prize 1953).
               - It guarantees efficiency (the attributions sum to the difference between prediction and expected value), symmetry, and monotonicity.
            2. **Correlation vs. Causation:**
               - A positive SHAP attribution indicates that a high feature value (e.g. `RSI_14 > 65`) mathematically increases the tree model's output conditional on the training distribution.
               - **It does NOT prove real-world causality:** for instance, an indicator does not "cause" an equity price to rise; rather, both reflect broader underlying market liquidity, order book dynamics, and investor sentiment.
            3. **Architecture Boundaries:**
               - TreeExplainer is exact for tree ensembles (`RandomForest`, `XGBoost`).
               - Deep recurrent architectures (`LSTM`, `GRU`) process 3D temporal sequences $(B, T, F)$ where temporal dependencies cannot be collapsed into static tabular features without losing temporal order.
            """)

    except Exception as exc:
        st.error(f"Error computing explainability metrics: {exc}")
