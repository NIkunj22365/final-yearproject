"""
StockVision AI — Page 8: Quantitative Risk & Volatility Analytics
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.
"""

from __future__ import annotations

import streamlit as st
import pandas as pd
import numpy as np

import config
from src.data.risk import RiskAnalyzer, RiskReport
from src.utils.ui_helpers import (
    apply_custom_theme,
    render_academic_disclaimer,
    render_sidebar_header_and_footer,
    load_cached_stock_data,
)

st.set_page_config(
    page_title=f"{config.PROJECT_TITLE} — Risk Analytics",
    page_icon="🛡️",
    layout="wide",
)

apply_custom_theme()
render_sidebar_header_and_footer(active_phase="Phase I Complete")

st.title("🛡️ Quantitative Risk & Volatility Analytics")
st.caption("Empirical market risk modeling: Value at Risk (VaR), Maximum Drawdown, Beta against NIFTY 50, and tail risk.")

render_academic_disclaimer()

# Controls: Asset & Lookback Window
c1, c2 = st.columns([2, 2])

with c1:
    selected_ticker = st.selectbox(
        "Select Target Asset",
        options=list(config.DEFAULT_EQUITIES.keys()),
        format_func=lambda s: f"{s} — {config.DEFAULT_EQUITIES[s].name} ({config.DEFAULT_EQUITIES[s].sector})",
    )

with c2:
    window_choice = st.radio(
        "Lookback Horizon Window",
        options=["1 Year (252 sessions)", "3 Years (756 sessions)", "5 Years (1,260 sessions)", "Full History"],
        index=0,
        horizontal=True,
    )

window_days_map = {
    "1 Year (252 sessions)": 252,
    "3 Years (756 sessions)": 756,
    "5 Years (1,260 sessions)": 1260,
    "Full History": None,
}
lookback_days = window_days_map[window_choice]

# Load Asset & Benchmark Data
asset_df = load_cached_stock_data(selected_ticker)
nifty_df = load_cached_stock_data("^NSEI")

if asset_df is None or asset_df.empty or len(asset_df) < 30:
    st.error(
        f"⚠️ **Insufficient Historical Data for `{selected_ticker}`**\n\n"
        "Quantitative risk analytics requires at least 30 verified daily sessions. "
        "Either the asset has not been ingested or provider returned 0 records (e.g. delisted/404)."
    )
else:
    try:
        report = RiskAnalyzer.calculate_risk_profile(
            asset_df=asset_df,
            benchmark_df=nifty_df,
            lookback_days=lookback_days,
            window_name=window_choice,
            benchmark_symbol="^NSEI (NIFTY 50)",
        )

        # Top KPI Metric Cards
        st.subheader(f"Risk Snapshot for {selected_ticker} ({report.lookback_window_name})")
        k1, k2, k3, k4 = st.columns(4)

        k1.metric("Annualized Volatility (σ)", f"{report.annualized_volatility_pct:.2f}%", delta=f"{report.sample_count} trading sessions", delta_color="off")
        k2.metric("95% Daily VaR (Historical)", f"{report.historical_var_95_pct:.2f}%", delta=f"- ₹ {report.historical_var_95_inr:,.2f} / day", delta_color="inverse")
        k3.metric("Maximum Drawdown (MDD)", f"{report.maximum_drawdown_pct:.2f}%", delta=f"Current DD: {report.current_drawdown_pct:.2f}%", delta_color="inverse")
        
        beta_str = f"{report.beta_nifty:.2f}" if report.beta_nifty is not None else "N/A"
        corr_str = f"Corr: {report.correlation_nifty:.2f}" if report.correlation_nifty is not None else "Aligned data needed"
        k4.metric("Beta vs NIFTY 50 (β)", beta_str, delta=corr_str, delta_color="off")

        # Heuristic Risk Banner
        st.info(
            f"🏷️ **Educational Risk Heuristic Rating:** **`{report.risk_heuristic_rating}`**  \n"
            f"• **Analysis Window:** {report.start_date} to {report.end_date} ({report.sample_count:,} sessions)  \n"
            f"• **Annualized Sharpe Ratio:** `{report.annualized_sharpe_ratio:.2f}` (Benchmark risk-free rate: ~6.5% Indian T-Bill)  \n"
            f"• *Notice: Educational classification heuristic only. Not personalized portfolio advice.*"
        )

        st.markdown("---")

        # Tabbed Visualizations
        tab_dd, tab_var, tab_beta, tab_table = st.tabs([
            "Underwater Drawdown Curve",
            "Tail Risk & Loss Distribution (VaR / CVaR)",
            "Market Beta & Regression",
            "Comprehensive Risk Table",
        ])

        with tab_dd:
            st.subheader("Underwater Equity Curve (Peak-to-Trough Drawdown %)")
            st.caption("Measures historical downside drop relative to running all-time peak closing prices.")

            # Compute running drawdowns for chart
            plot_df = asset_df.copy()
            if lookback_days is not None:
                plot_df = plot_df.tail(lookback_days).copy()
            plot_df["Date"] = pd.to_datetime(plot_df["Date"])
            plot_df = plot_df.sort_values(by="Date", ascending=True)

            price_col = "Adj_Close" if "Adj_Close" in plot_df.columns else "Close"
            cum_max = plot_df[price_col].cummax()
            plot_df["Drawdown_Pct"] = ((plot_df[price_col] - cum_max) / cum_max) * 100.0

            dd_chart_data = plot_df.set_index("Date")[["Drawdown_Pct"]].rename(
                columns={"Drawdown_Pct": f"{selected_ticker} Drawdown (%)"}
            )
            st.line_chart(dd_chart_data, use_container_width=True)

            d_col1, d_col2 = st.columns(2)
            with d_col1:
                st.markdown(f"• **Historical Peak Date:** `{report.mdd_peak_date}`")
            with d_col2:
                st.markdown(f"• **Deepest Trough Date:** `{report.mdd_trough_date}`")

        with tab_var:
            st.subheader("Daily Return Distribution & Value at Risk (VaR) Cutoffs")
            st.caption("Distribution of daily percentage returns with historical 95% and 99% downside tail risk percentiles.")

            clean_rets = plot_df[price_col].pct_change().dropna() * 100.0
            
            v_col1, v_col2, v_col3 = st.columns(3)
            v_col1.metric("95% 1-Day VaR (Loss)", f"{report.historical_var_95_pct:.2f}%", f"₹ {report.historical_var_95_inr:,.2f}")
            v_col2.metric("99% 1-Day VaR (Extreme)", f"{report.historical_var_99_pct:.2f}%", f"₹ {report.historical_var_99_inr:,.2f}")
            v_col3.metric("95% Conditional VaR (CVaR)", f"{report.cvar_95_pct:.2f}%", f"₹ {report.cvar_95_inr:,.2f}")

            # Return histogram
            hist_vals, bin_edges = np.histogram(clean_rets, bins=50)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
            hist_df = pd.DataFrame({
                "Daily Return (%)": np.round(bin_centers, 2),
                "Frequency": hist_vals,
            }).set_index("Daily Return (%)")
            st.bar_chart(hist_df, use_container_width=True)

            st.caption(
                f"95% Historical VaR implies that on 95% of trading sessions, daily losses did not exceed "
                f"{report.historical_var_95_pct:.2f}%. Conditional VaR (Expected Shortfall) measures the expected loss "
                f"when losses breach the 95% VaR threshold ({report.cvar_95_pct:.2f}%)."
            )

        with tab_beta:
            st.subheader(f"Sensitivity Analysis: {selected_ticker} vs. NIFTY 50 (`^NSEI`)")
            st.caption("Evaluates systematic market risk and return covariance against the broad market index.")

            if report.beta_nifty is not None:
                b1, b2, b3 = st.columns(3)
                b1.metric("Market Beta (β)", f"{report.beta_nifty:.3f}")
                b2.metric("Pearson Correlation (r)", f"{report.correlation_nifty:.3f}")
                b3.metric("Variance Explained (R²)", f"{report.r_squared_nifty:.3f}")

                st.markdown(
                    f"• **Interpretation:** A beta of `{report.beta_nifty:.2f}` implies that for a 1.0% change in NIFTY 50, "
                    f"`{selected_ticker}` historically moved by `{report.beta_nifty:+.2f}%` on average.  \n"
                    f"• **Systematic vs. Idiosyncratic Risk:** `{report.r_squared_nifty * 100:.1f}%` of the asset's return variance "
                    f"is explained by broader market movements; the remaining `{100 - report.r_squared_nifty * 100:.1f}%` "
                    f"is asset-specific (idiosyncratic) variance."
                )
            else:
                st.warning("Insufficient aligned trading sessions with NIFTY 50 to compute Beta.")

        with tab_table:
            st.subheader("Full Quantitative Risk Metric Summary")
            
            summary_records = [
                {"Metric": "Asset Symbol", "Value": selected_ticker, "Unit / Standard": "NSE Equities"},
                {"Metric": "Benchmark Symbol", "Value": report.benchmark_symbol, "Unit / Standard": "Broad Market Index"},
                {"Metric": "Analysis Window", "Value": f"{report.start_date} to {report.end_date}", "Unit / Standard": f"{report.sample_count} trading sessions"},
                {"Metric": "Latest Verified Price", "Value": f"₹ {report.latest_price:,.2f}", "Unit / Standard": "INR"},
                {"Metric": "Annualized Volatility (σ)", "Value": f"{report.annualized_volatility_pct:.2f}%", "Unit / Standard": "Daily std × √252"},
                {"Metric": "Annualized Historical Return", "Value": f"{report.annualized_return_pct:+.2f}%", "Unit / Standard": "Daily mean × 252"},
                {"Metric": "Annualized Sharpe Ratio", "Value": f"{report.annualized_sharpe_ratio:.2f}", "Unit / Standard": "Risk-Free: 6.5% T-Bill"},
                {"Metric": "Historical VaR (95%)", "Value": f"{report.historical_var_95_pct:.2f}% (₹ {report.historical_var_95_inr:,.2f})", "Unit / Standard": "Empirical 5th percentile"},
                {"Metric": "Historical VaR (99%)", "Value": f"{report.historical_var_99_pct:.2f}% (₹ {report.historical_var_99_inr:,.2f})", "Unit / Standard": "Empirical 1st percentile"},
                {"Metric": "Parametric Gaussian VaR (95%)", "Value": f"{report.parametric_var_95_pct:.2f}%", "Unit / Standard": "μ - 1.645σ"},
                {"Metric": "Parametric Gaussian VaR (99%)", "Value": f"{report.parametric_var_99_pct:.2f}%", "Unit / Standard": "μ - 2.326σ"},
                {"Metric": "Conditional VaR / Expected Shortfall (95%)", "Value": f"{report.cvar_95_pct:.2f}% (₹ {report.cvar_95_inr:,.2f})", "Unit / Standard": "E[R | R ≤ -VaR95]"},
                {"Metric": "Maximum Drawdown (MDD)", "Value": f"{report.maximum_drawdown_pct:.2f}%", "Unit / Standard": "Peak-to-Trough drop"},
                {"Metric": "MDD Peak Date", "Value": report.mdd_peak_date, "Unit / Standard": "Date of peak closing price"},
                {"Metric": "MDD Trough Date", "Value": report.mdd_trough_date, "Unit / Standard": "Date of deepest drawdown"},
                {"Metric": "Current Drawdown from Peak", "Value": f"{report.current_drawdown_pct:.2f}%", "Unit / Standard": "Drop from running peak"},
                {"Metric": "Beta vs NIFTY 50", "Value": str(report.beta_nifty or 'N/A'), "Unit / Standard": "Cov(R_a, R_m) / Var(R_m)"},
                {"Metric": "Correlation vs NIFTY 50", "Value": str(report.correlation_nifty or 'N/A'), "Unit / Standard": "Pearson coefficient r"},
                {"Metric": "Risk Classification Rating", "Value": report.risk_heuristic_rating, "Unit / Standard": "Educational heuristic"},
            ]

            summary_df = pd.DataFrame(summary_records)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

            # Export CSV button
            csv_bytes = summary_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"📥 Export Risk Assessment Report ({selected_ticker})",
                data=csv_bytes,
                file_name=f"{selected_ticker}_risk_report.csv",
                mime="text/csv",
            )

        st.markdown("---")

        # Methodology Notes
        with st.expander("📚 Academic Methodology: Risk Modeling Standards & Formulas"):
            st.markdown(r"""
            ### Quantitative Risk Modeling Formulas
            1. **Annualized Volatility:**
               $$\sigma_{ann} = \sqrt{252} \times \sqrt{\frac{1}{N-1} \sum_{t=1}^{N} (R_t - \bar{R})^2}$$
            2. **Historical vs. Parametric VaR:**
               - **Historical VaR** makes zero parametric assumptions regarding return normality, using empirical quantiles of historical daily price changes.
               - **Parametric VaR** assumes $R_t \sim \mathcal{N}(\mu, \sigma^2)$, which can significantly underestimate fat-tail risk during market crises.
            3. **Conditional VaR (Expected Shortfall):**
               $$\text{CVaR}_{\alpha} = -E[R \mid R \le -\text{VaR}_{\alpha}]$$
               Expected Shortfall is a coherent risk measure (subadditive), unlike standard VaR.
            4. **Beta Calculation:**
               $$\beta = \frac{\sum (R_{asset} - \bar{R}_{asset})(R_{mkt} - \bar{R}_{mkt})}{\sum (R_{mkt} - \bar{R}_{mkt})^2}$$
            """)

    except Exception as exc:
        st.error(f"Error calculating quantitative risk profile: {exc}")
