"""
StockVision AI — Page 4: Prediction Center
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.
"""

from __future__ import annotations

import json
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np

import config
from src.models.evaluation import TimeSeriesSplitter
from src.models.uncertainty import ConformalIntervalPredictor
from src.utils.ui_helpers import (
    apply_custom_theme,
    render_academic_disclaimer,
    render_sidebar_header_and_footer,
    load_cached_features,
    load_cached_eval_results,
    load_cached_training_registry,
    load_cached_model,
)

st.set_page_config(
    page_title=f"{config.PROJECT_TITLE} — Prediction Center",
    page_icon="🎯",
    layout="wide",
)

apply_custom_theme()
render_sidebar_header_and_footer(active_phase="Phase G Complete")

st.title("🎯 Multi-Horizon Market Prediction Center")
st.caption("Generate, audit, and benchmark educational machine-learning forecasts across 1, 5, and 20 trading days.")

render_academic_disclaimer()

# Load Training Registry and Evaluation Data
registry_data = load_cached_training_registry()
eval_data = load_cached_eval_results()

if not registry_data or "models" not in registry_data:
    st.info(
        "ℹ️ **No trained models detected in registry.**\n\n"
        "Trained models must be generated in Phase D & E before predictions can be generated."
    )
else:
    available_tickers = list(registry_data["models"].keys())

    if not available_tickers:
        st.warning("Training registry is empty. Please verify model training runs.")
    else:
        # User Selection Controls
        c_tick, c_horiz, c_mode = st.columns(3)
        
        with c_tick:
            selected_ticker = st.selectbox(
                "Select Asset",
                options=available_tickers,
                format_func=lambda s: f"{s} — {config.DEFAULT_EQUITIES[s].name if s in config.DEFAULT_EQUITIES else s}",
            )

        with c_horiz:
            selected_horizon = st.selectbox(
                "Forecast Horizon (Trading Days)",
                options=[1, 5, 20],
                format_func=lambda h: f"{h} Trading Day{'s' if h > 1 else ''} (~{int(h * 1.4)} calendar days)",
                index=0,
            )

        h_str = f"{selected_horizon}d"
        stock_eval = eval_data.get(selected_ticker, {}).get(h_str, {})
        val_best_model = stock_eval.get("selected_best_model", "XGBoost")
        val_best_mae = stock_eval.get("best_validation_mae", None)

        with c_mode:
            selection_mode = st.radio(
                "Model Selection Mode",
                options=["Auto-Select Best (Validation MAE)", "Manual Algorithm Selection"],
                index=0,
                horizontal=False,
            )

        if selection_mode == "Auto-Select Best (Validation MAE)":
            selected_model_name = val_best_model
            mae_desc = f"₹ {val_best_mae:.2f}" if val_best_mae is not None else "N/A"
            st.success(
                f"🏆 **Auto-Selected Algorithm: `{selected_model_name}`**  \n"
                f"• **Criterion:** Lowest Validation MAE (**{mae_desc}**) on identical 15% validation split.  \n"
                f"• **Protocol:** Strict validation-only selection; test set kept untouched."
            )
        else:
            selected_model_name = st.selectbox(
                "Choose Algorithm",
                options=["RandomForest", "XGBoost", "ARIMA", "LSTM", "GRU"],
                index=0,
            )

        # Load Feature Data
        feat_df = load_cached_features(selected_ticker)

        if feat_df is None or feat_df.empty:
            st.error(f"Feature dataset missing for `{selected_ticker}`.")
        else:
            # Load model artifact via cached resource loader
            model, metadata, err_msg = load_cached_model(selected_model_name, selected_ticker, selected_horizon)

            if err_msg or model is None or metadata is None:
                st.error(f"⚠️ {err_msg or 'Could not load model artifact.'}")
            else:
                # Prediction Execution
                try:
                    latest_row = feat_df.iloc[-1:].copy()
                    data_cutoff_date = pd.to_datetime(latest_row["Date"].iloc[0]).strftime("%Y-%m-%d")
                    current_price = float(latest_row["Adj_Close"].iloc[0])

                    pred_series = model.predict(latest_row)
                    pred_price = float(pred_series[0])
                    implied_change = pred_price - current_price
                    implied_return = (implied_change / current_price) * 100.0

                    # Calculate projected target date (+h business days)
                    cutoff_dt = pd.to_datetime(data_cutoff_date)
                    proj_dt = cutoff_dt + pd.offsets.BDay(selected_horizon)
                    projected_date_str = proj_dt.strftime("%Y-%m-%d")

                    # Model Evaluation Metrics lookup
                    model_eval_info = stock_eval.get("models", {}).get(selected_model_name, {})
                    val_metrics = model_eval_info.get("validation", {})
                    test_metrics = model_eval_info.get("test", {})

                    # Compute Conformal Prediction Interval using chronological validation split
                    interval_info = None
                    try:
                        target_col = f"target_price_{selected_horizon}d"
                        splitter = TimeSeriesSplitter()
                        train_df, val_df, test_df, _ = splitter.split(feat_df, target_col=target_col)
                        conf_pred = ConformalIntervalPredictor(
                            model=model,
                            validation_df=val_df,
                            target_col=target_col,
                        )
                        interval_info = conf_pred.predict_interval(
                            feature_row=latest_row,
                            nominal_coverage=0.90,
                            test_df=test_df,
                        )
                    except Exception as conf_err:
                        interval_info = None

                    st.markdown("---")

                    # KPI Cards
                    k1, k2, k3, k4 = st.columns(4)
                    k1.metric("Data Cutoff Date", data_cutoff_date, delta="Latest Historical Session", delta_color="off")
                    k2.metric("Latest Verified Price", f"₹ {current_price:,.2f}")
                    
                    direction_symbol = "▲" if implied_change >= 0 else "▼"
                    direction_text = "Bullish / Up" if implied_change >= 0 else "Bearish / Down"
                    k3.metric(
                        label=f"Projected Price ({selected_horizon}d: {projected_date_str})",
                        value=f"₹ {pred_price:,.2f}",
                        delta=f"{implied_change:+,.2f} ({implied_return:+.2f}%) {direction_symbol}",
                    )

                    val_mae_disp = val_metrics.get("mae", metadata.get("train_metrics", {}).get("in_sample_mae", 0.0))
                    k4.metric("Validation MAE", f"₹ {val_mae_disp:.2f}", delta=f"Test MAE: ₹ {test_metrics.get('mae', 0.0):.2f}", delta_color="off")

                    # Conformal Prediction Uncertainty Banner
                    if interval_info is not None:
                        cov_str = f"• Empirical Test Set Coverage: **{interval_info.empirical_test_coverage:.1f}%**  \n" if interval_info.empirical_test_coverage is not None else ""
                        st.info(
                            f"📐 **90% Conformal Prediction Uncertainty Interval:**  \n"
                            f"• **Expected Range:** **₹ {interval_info.lower_bound:,.2f}** to **₹ {interval_info.upper_bound:,.2f}** (Width: ₹ {interval_info.interval_width:,.2f})  \n"
                            f"{cov_str}"
                            f"• **Calibration Split:** {interval_info.calibration_samples} chronological validation sessions ({interval_info.calibration_period})  \n"
                            f"• *Method:* `{interval_info.method}`. *Notice:* Non-guaranteed range; reflects empirical non-conformity residuals."
                        )

                    st.markdown("---")

                    # Actual-vs-Forecast Visualization
                    st.subheader(f"Historical Price Path & Projected {selected_horizon}-Day Forecast")

                    # Construct projection chart: recent 90 sessions + projected point
                    recent_90 = feat_df.tail(90).copy()
                    recent_90 = recent_90.sort_values(by="Date", ascending=True).reset_index(drop=True)
                    
                    # Create combined dataframe for visualization
                    chart_records = []
                    for _, r in recent_90.iterrows():
                        chart_records.append({
                            "Date": r["Date"],
                            "Actual Price": r["Adj_Close"],
                            "SMA 20": r.get("SMA_20", np.nan),
                            "Forecast Projection": np.nan,
                        })
                    
                    # Add current cutoff point to projection line to make a contiguous line
                    chart_records[-1]["Forecast Projection"] = current_price

                    # Add projected future point
                    chart_records.append({
                        "Date": proj_dt,
                        "Actual Price": np.nan,
                        "SMA 20": np.nan,
                        "Forecast Projection": pred_price,
                    })

                    proj_chart_df = pd.DataFrame(chart_records).set_index("Date")
                    st.line_chart(proj_chart_df, use_container_width=True)

                    st.caption(
                        f"Solid line: Verified historical daily close. "
                        f"Dotted/accent extension: Projected {selected_horizon}-day point forecast (₹ {pred_price:,.2f}) as of {projected_date_str}."
                    )

                    st.markdown("---")

                    # Model Provenance & Performance Card
                    st.subheader(f"Model Provenance & Generalization Audit (`{selected_model_name}`)")
                    
                    p_col1, p_col2 = st.columns(2)
                    with p_col1:
                        st.markdown(
                            f"• **Algorithm Architecture:** `{selected_model_name}`  \n"
                            f"• **Target Variable:** `target_price_{selected_horizon}d`  \n"
                            f"• **Training Interval:** {metadata.get('train_start_date', '—')} to {metadata.get('train_end_date', '—')} ({metadata.get('train_samples', 0):,} days)  \n"
                            f"• **Input Features:** {len(metadata.get('feature_names', []))} engineered features  \n"
                            f"• **Feature Scaling:** StandardScaler fitted exclusively on training split ($X_{{train}}$)."
                        )
                    with p_col2:
                        st.markdown(
                            f"• **Validation MAE:** ₹ {val_metrics.get('mae', 0.0):.2f} (Safe MAPE: {val_metrics.get('safe_mape', 0.0):.2f}%)  \n"
                            f"• **Validation Directional Accuracy:** {val_metrics.get('directional_accuracy', 0.0):.1f}%  \n"
                            f"• **Untouched Test MAE:** ₹ {test_metrics.get('mae', 0.0):.2f} (Evaluated strictly once)  \n"
                            f"• **Untouched Test Directional Accuracy:** {test_metrics.get('directional_accuracy', 0.0):.1f}%  \n"
                            f"• **Directional Signal:** **{direction_text}**"
                        )

                    # Metadata Explorer
                    with st.expander("🔍 View Technical Model Metadata & Hyperparameters"):
                        st.json(metadata)

                except Exception as exc:
                    st.error(f"Error computing prediction: {exc}")
