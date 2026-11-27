"""
StockVision AI — Page 5: Model Lab & Evaluation Benchmark
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.
"""

from __future__ import annotations

import json
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np

import config
from src.utils.ui_helpers import (
    apply_custom_theme,
    render_academic_disclaimer,
    render_sidebar_header_and_footer,
    load_cached_eval_results,
)

st.set_page_config(
    page_title=f"{config.PROJECT_TITLE} — Model Lab",
    page_icon="🧪",
    layout="wide",
)

apply_custom_theme()
render_sidebar_header_and_footer(active_phase="Phase G Complete")

st.title("🧪 Model Lab & Performance Comparison")
st.caption("Benchmark ARIMA, Random Forest, XGBoost, LSTM, and GRU on validation vs test splits.")

render_academic_disclaimer()

# Load evaluation results via cached loader
eval_data = load_cached_eval_results()

if not eval_data:
    st.info(
        "ℹ️ **Evaluation report pending generation.**\n\n"
        "Multi-model evaluation across walk-forward validation and untouched test sets "
        "has not yet completed."
    )
else:
    available_tickers = list(eval_data.keys())

    if not available_tickers:
        st.warning("No evaluated tickers found in report.")
    else:
        # Selector Controls
        c1, c2 = st.columns(2)
        with c1:
            selected_ticker = st.selectbox(
                "Select Asset for Evaluation",
                options=available_tickers,
                format_func=lambda s: f"{s} — {config.DEFAULT_EQUITIES[s].name if s in config.DEFAULT_EQUITIES else s}",
            )
        with c2:
            selected_horizon = st.selectbox(
                "Select Target Horizon",
                options=["1d", "5d", "20d"],
                format_func=lambda h: f"{h} Forecast Window",
            )

        horizon_eval = eval_data.get(selected_ticker, {}).get(selected_horizon, {})

        if not horizon_eval:
            st.warning(f"No evaluation records for {selected_ticker} ({selected_horizon}).")
        else:
            # Chronological Split Date Boundaries
            bounds = horizon_eval.get("split_boundaries", {})
            st.subheader("Chronological Date-Based Split Boundaries")
            b1, b2, b3 = st.columns(3)
            b1.metric(
                "Training Split (70%)",
                f"{bounds.get('train_samples', 0):,} days",
                f"{bounds.get('train_start', '—')} to {bounds.get('train_end', '—')}",
            )
            b2.metric(
                "Validation Split (15%)",
                f"{bounds.get('val_samples', 0):,} days",
                f"{bounds.get('val_start', '—')} to {bounds.get('val_end', '—')}",
            )
            b3.metric(
                "Final Test Split (15%)",
                f"{bounds.get('test_samples', 0):,} days",
                f"{bounds.get('test_start', '—')} to {bounds.get('test_end', '—')}",
            )

            st.markdown("---")

            # Winning Model Banner
            best_model = horizon_eval.get("selected_best_model", "—")
            best_mae = horizon_eval.get("best_validation_mae", 0.0)
            st.success(
                f"🏆 **Validation-Selected Model: `{best_model}`**  \n"
                f"• **Selection Rule:** Lowest Validation MAE (**₹ {best_mae:.2f}**) across identical validation observations.  \n"
                f"• **Leakage Safeguard:** Selection made strictly on validation split without looking at final test data."
            )

            # Comparative Metrics Table
            st.subheader(f"Multi-Model Performance Table ({selected_ticker} — {selected_horizon})")

            models_dict = horizon_eval.get("models", {})
            comparison_rows = []

            for m_name, m_info in models_dict.items():
                if "error" in m_info:
                    continue
                v_m = m_info.get("validation", {})
                t_m = m_info.get("test", {})
                is_best = m_info.get("is_selected_best", False)
                is_base = m_info.get("is_baseline", False) or m_name == "NaivePersistence"

                comparison_rows.append({
                    "Model": m_name,
                    "Selection Status": "🏆 Selected Best" if is_best else ("📌 Baseline" if is_base else "Candidate"),
                    "Val MAE (₹)": v_m.get("mae", np.nan),
                    "Val RMSE (₹)": v_m.get("rmse", np.nan),
                    "Val safe MAPE (%)": v_m.get("safe_mape", np.nan),
                    "Val sMAPE (%)": v_m.get("smape", np.nan),
                    "Val R²": v_m.get("r2", np.nan),
                    "Val Directional Acc (%)": v_m.get("directional_accuracy", np.nan),
                    "Test MAE (₹)": t_m.get("mae", np.nan),
                    "Test RMSE (₹)": t_m.get("rmse", np.nan),
                    "Test Directional Acc (%)": t_m.get("directional_accuracy", np.nan),
                })

            comp_df = pd.DataFrame(comparison_rows).sort_values(by="Val MAE (₹)", ascending=True)
            st.dataframe(comp_df, use_container_width=True, hide_index=True)

            # Download CSV button
            csv_bytes = comp_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"📥 Export Evaluation Metrics ({selected_ticker} — {selected_horizon})",
                data=csv_bytes,
                file_name=f"{selected_ticker}_{selected_horizon}_model_evaluation.csv",
                mime="text/csv",
            )

            st.markdown("---")

            # Comparative Charts
            tab_val, tab_test, tab_da, tab_horizons, tab_matrix = st.tabs([
                "Validation Error (MAE & RMSE)",
                "Test Set Error (Out-of-Sample)",
                "Directional Accuracy",
                "Horizon Error Scaling",
                "Cross-Stock Leaderboard",
            ])

            with tab_val:
                st.subheader("Validation Error by Model (Lower is Better)")
                val_chart_df = comp_df.set_index("Model")[["Val MAE (₹)", "Val RMSE (₹)"]]
                st.bar_chart(val_chart_df, use_container_width=True)

            with tab_test:
                st.subheader("Untouched Final Test Set Error (Evaluated Once)")
                test_chart_df = comp_df.set_index("Model")[["Test MAE (₹)", "Test RMSE (₹)"]]
                st.bar_chart(test_chart_df, use_container_width=True)

            with tab_da:
                st.subheader("Directional Accuracy / Hit Rate (%) (Higher is Better)")
                da_chart_df = comp_df.set_index("Model")[["Val Directional Acc (%)", "Test Directional Acc (%)"]]
                st.bar_chart(da_chart_df, use_container_width=True)

            with tab_horizons:
                st.subheader(f"Forecast Error Scaling Across Horizons for {selected_ticker}")
                h_rows = []
                for h_key in ["1d", "5d", "20d"]:
                    h_data = eval_data.get(selected_ticker, {}).get(h_key, {})
                    h_best = h_data.get("selected_best_model", "—")
                    b_val_mae = h_data.get("best_validation_mae", np.nan)
                    t_best_mae = h_data.get("models", {}).get(h_best, {}).get("test", {}).get("mae", np.nan)
                    h_rows.append({
                        "Horizon": h_key,
                        "Best Algorithm": h_best,
                        "Validation MAE (₹)": b_val_mae,
                        "Test MAE (₹)": t_best_mae,
                    })
                st.dataframe(pd.DataFrame(h_rows), use_container_width=True, hide_index=True)

            with tab_matrix:
                st.subheader("Cross-Stock Validation Selection Matrix")
                st.caption("Winning algorithm for each stock and forecast horizon determined strictly by validation MAE.")
                matrix_rows = []
                for t_sym in available_tickers:
                    row_dict = {"Ticker": t_sym}
                    for h_k in ["1d", "5d", "20d"]:
                        h_d = eval_data.get(t_sym, {}).get(h_k, {})
                        win = h_d.get("selected_best_model", "—")
                        win_mae = h_d.get("best_validation_mae", None)
                        mae_str = f" (₹{win_mae:.1f})" if win_mae is not None else ""
                        row_dict[f"{h_k} Best"] = f"{win}{mae_str}"
                    matrix_rows.append(row_dict)
                st.dataframe(pd.DataFrame(matrix_rows), use_container_width=True, hide_index=True)

            st.markdown("---")

            # Academic Viva Guidance on Metric Limitations
            with st.expander("📚 Academic Methodology & Viva Reference: Evaluation Metrics"):
                st.markdown(r"""
                ### Why Multiple Metrics Matter in Time-Series Forecasting
                1. **MAE vs. RMSE:**
                   - **MAE (Mean Absolute Error):** Measures average absolute deviation in the original unit (INR ₹). Robust to large market outliers.
                   - **RMSE (Root Mean Squared Error):** Penalizes large forecast mistakes quadratically. Useful for measuring extreme tail risks.
                2. **Why Percentage Metrics (MAPE) Require Safeguards:**
                   - Unchecked MAPE diverges towards infinity if target prices or returns approach zero.
                   - **Safe MAPE** applies a denominator lower bound $\epsilon = 10^{-6}$ to prevent division by zero.
                   - **sMAPE (Symmetric MAPE):** Bounds the relative error between 0% and 200%.
                3. **Why $R^2$ Alone Is Insufficient:**
                   - For non-stationary stock price series, high $R^2$ often simply reflects overall price trends rather than predictive skill. In differenced return space, $R^2$ can legitimately be close to zero or negative.
                4. **Directional Accuracy (Hit Rate):**
                   - In trading and educational simulation, predicting the correct sign of price movement (positive vs. negative return) is frequently more valuable than minimizing squared point error.
                5. **Model Selection Protocol:**
                   - Models are selected **exclusively** on the Validation period. The final Test period is evaluated strictly **once** to simulate live production deployment.
                6. **Naive Persistence Benchmark ($\hat{y}_{t+h} = y_t$):**
                   - In financial asset price series exhibiting martingale / near-random-walk dynamics, yesterday's price is often a strong point-prediction baseline for tomorrow's level.
                   - However, naive persistence produces zero directional signal (0% active trading capability). Machine learning models target price movement direction and risk dynamics, which is why Directional Accuracy and risk-adjusted metrics are evaluated alongside raw MAE.
                """)
