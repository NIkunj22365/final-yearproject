"""
StockVision AI — Quantitative Risk Analytics Engine
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Calculates annualized volatility, Historical and Parametric Value at Risk (VaR 95% & 99%),
Conditional Value at Risk (CVaR / Expected Shortfall), Maximum Drawdown, and Beta against NIFTY 50.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

import config

logger = logging.getLogger(__name__)


@dataclass
class RiskReport:
    """Represents a comprehensive quantitative market risk assessment."""
    symbol: str
    benchmark_symbol: str
    lookback_window_name: str
    sample_count: int
    start_date: str
    end_date: str
    latest_price: float
    annualized_return_pct: float
    annualized_volatility_pct: float
    historical_var_95_pct: float
    historical_var_95_inr: float
    historical_var_99_pct: float
    historical_var_99_inr: float
    parametric_var_95_pct: float
    parametric_var_99_pct: float
    cvar_95_pct: float  # Expected Shortfall (95%)
    cvar_95_inr: float
    maximum_drawdown_pct: float
    mdd_peak_date: str
    mdd_trough_date: str
    current_drawdown_pct: float
    beta_nifty: Optional[float]
    correlation_nifty: Optional[float]
    r_squared_nifty: Optional[float]
    annualized_sharpe_ratio: float
    return_frequency: str
    annualization_factor: int
    risk_heuristic_rating: str
    academic_disclaimer: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class RiskAnalyzer:
    """
    Computes rigorous market risk metrics using verified historical daily returns.
    """

    TRADING_DAYS_PER_YEAR = 252
    DEFAULT_RISK_FREE_RATE = 0.065  # ~6.5% annualized risk-free rate (RBI 91-day T-Bill)

    @classmethod
    def calculate_risk_profile(
        cls,
        asset_df: pd.DataFrame,
        benchmark_df: Optional[pd.DataFrame] = None,
        lookback_days: Optional[int] = None,
        window_name: str = "Full Available History",
        benchmark_symbol: str = "^NSEI",
    ) -> RiskReport:
        """
        Computes the complete quantitative risk profile for an asset.
        """
        if asset_df is None or len(asset_df) < 30:
            raise ValueError("Insufficient data to compute risk profile (minimum 30 sessions required).")

        df = asset_df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(by="Date", ascending=True).reset_index(drop=True)

        if lookback_days is not None and len(df) > lookback_days:
            df = df.tail(lookback_days).copy().reset_index(drop=True)

        price_col = "Adj_Close" if "Adj_Close" in df.columns else "Close"
        prices = df[price_col].values
        dates = df["Date"]

        start_date = dates.iloc[0].strftime("%Y-%m-%d")
        end_date = dates.iloc[-1].strftime("%Y-%m-%d")
        latest_price = float(prices[-1])

        # Daily percentage returns
        df["Return"] = df[price_col].pct_change()
        clean_returns = df["Return"].dropna().values

        if len(clean_returns) < 20:
            raise ValueError("Insufficient return observations after differencing.")

        # 1. Annualized Return & Volatility
        mean_daily_return = float(np.mean(clean_returns))
        ann_return_pct = round(mean_daily_return * cls.TRADING_DAYS_PER_YEAR * 100.0, 2)

        daily_vol = float(np.std(clean_returns, ddof=1))
        ann_vol_pct = round(daily_vol * np.sqrt(cls.TRADING_DAYS_PER_YEAR) * 100.0, 2)

        # 2. Historical Value at Risk (VaR)
        # Expressed as a positive loss percentage
        hist_var_95 = float(-np.percentile(clean_returns, 5.0))
        hist_var_99 = float(-np.percentile(clean_returns, 1.0))

        hist_var_95_pct = round(hist_var_95 * 100.0, 2)
        hist_var_99_pct = round(hist_var_99 * 100.0, 2)
        hist_var_95_inr = round(latest_price * hist_var_95, 2)
        hist_var_99_inr = round(latest_price * hist_var_99, 2)

        # 3. Parametric Gaussian VaR
        # VaR_alpha = -(mu - z * sigma)
        param_var_95 = float(-(mean_daily_return - 1.6449 * daily_vol))
        param_var_99 = float(-(mean_daily_return - 2.3263 * daily_vol))
        param_var_95_pct = round(param_var_95 * 100.0, 2)
        param_var_99_pct = round(param_var_99 * 100.0, 2)

        # 4. Conditional Value at Risk (CVaR 95% / Expected Shortfall)
        tail_losses_95 = clean_returns[clean_returns <= -hist_var_95]
        if len(tail_losses_95) > 0:
            cvar_95 = float(-np.mean(tail_losses_95))
        else:
            cvar_95 = hist_var_95
        cvar_95_pct = round(cvar_95 * 100.0, 2)
        cvar_95_inr = round(latest_price * cvar_95, 2)

        # 5. Maximum Drawdown & High-Water Mark
        cum_max = np.maximum.accumulate(prices)
        drawdowns = (prices - cum_max) / cum_max
        max_dd = float(np.min(drawdowns))
        mdd_pct = round(max_dd * 100.0, 2)

        trough_idx = int(np.argmin(drawdowns))
        peak_idx = int(np.argmax(prices[:trough_idx + 1])) if trough_idx > 0 else 0

        mdd_peak_date = dates.iloc[peak_idx].strftime("%Y-%m-%d")
        mdd_trough_date = dates.iloc[trough_idx].strftime("%Y-%m-%d")
        current_dd_pct = round(float(drawdowns[-1]) * 100.0, 2)

        # 6. Beta vs Benchmark (e.g. NIFTY 50)
        beta_val = None
        corr_val = None
        r2_val = None

        if benchmark_df is not None and not benchmark_df.empty:
            bm = benchmark_df.copy()
            bm["Date"] = pd.to_datetime(bm["Date"])
            bm_price_col = "Adj_Close" if "Adj_Close" in bm.columns else "Close"
            bm["BM_Return"] = bm[bm_price_col].pct_change()
            
            # Align on Date via inner join
            merged = pd.merge(
                df[["Date", "Return"]],
                bm[["Date", "BM_Return"]],
                on="Date",
                how="inner",
            ).dropna()

            if len(merged) >= 30:
                asset_r = merged["Return"].values
                bm_r = merged["BM_Return"].values

                cov_matrix = np.cov(asset_r, bm_r)
                var_bm = cov_matrix[1, 1]
                cov_ab = cov_matrix[0, 1]

                if var_bm > 1e-10:
                    beta_val = round(float(cov_ab / var_bm), 3)

                corr_matrix = np.corrcoef(asset_r, bm_r)
                corr_val = round(float(corr_matrix[0, 1]), 3)
                r2_val = round(float(corr_val ** 2), 3)

        # 7. Annualized Sharpe Ratio
        excess_return = (mean_daily_return * cls.TRADING_DAYS_PER_YEAR) - cls.DEFAULT_RISK_FREE_RATE
        ann_vol = daily_vol * np.sqrt(cls.TRADING_DAYS_PER_YEAR)
        sharpe = round(float(excess_return / ann_vol) if ann_vol > 0 else 0.0, 2)

        # 8. Educational Risk Rating Heuristic
        if ann_vol_pct < 18.0 and abs(mdd_pct) < 20.0:
            heuristic = "Conservative / Low Volatility"
        elif ann_vol_pct < 28.0 and abs(mdd_pct) < 35.0:
            heuristic = "Moderate Market Risk"
        elif ann_vol_pct < 40.0:
            heuristic = "Elevated Volatility / Growth"
        else:
            heuristic = "High Volatility / Extreme Tail Risk"

        disclaimer = (
            "Risk metrics represent historical statistical properties and educational heuristics. "
            "They do NOT constitute personalized investment risk profiling or guaranteed drawdown protection."
        )

        sym = df["symbol"].iloc[0] if "symbol" in df.columns else "Asset"

        return RiskReport(
            symbol=sym,
            benchmark_symbol=benchmark_symbol,
            lookback_window_name=window_name,
            sample_count=len(clean_returns),
            start_date=start_date,
            end_date=end_date,
            latest_price=latest_price,
            annualized_return_pct=ann_return_pct,
            annualized_volatility_pct=ann_vol_pct,
            historical_var_95_pct=hist_var_95_pct,
            historical_var_95_inr=hist_var_95_inr,
            historical_var_99_pct=hist_var_99_pct,
            historical_var_99_inr=hist_var_99_inr,
            parametric_var_95_pct=param_var_95_pct,
            parametric_var_99_pct=param_var_99_pct,
            cvar_95_pct=cvar_95_pct,
            cvar_95_inr=cvar_95_inr,
            maximum_drawdown_pct=mdd_pct,
            mdd_peak_date=mdd_peak_date,
            mdd_trough_date=mdd_trough_date,
            current_drawdown_pct=current_dd_pct,
            beta_nifty=beta_val,
            correlation_nifty=corr_val,
            r_squared_nifty=r2_val,
            annualized_sharpe_ratio=sharpe,
            return_frequency="Daily End-of-Day (EOD)",
            annualization_factor=cls.TRADING_DAYS_PER_YEAR,
            risk_heuristic_rating=heuristic,
            academic_disclaimer=disclaimer,
        )
