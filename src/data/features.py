"""
StockVision AI — Feature Engineering Pipeline
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Enforces strict time-series integrity:
1. Strictly backward-looking windows (center=False).
2. Zero future lookahead bias in feature computation.
3. Explicit target definitions for forecast horizons 1, 5, and 20 trading days.
4. Clean date alignment for market benchmarks (^NSEI, ^BSESN, ^INDIAVIX).
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

import config

logger = logging.getLogger(__name__)


@dataclass
class FeatureMetadata:
    name: str
    category: str
    description: str
    formula: str
    warmup_period: int
    leakage_safeguard: str


# Catalog of all engineered features for documentation and viva audits
FEATURE_REGISTRY: List[FeatureMetadata] = [
    FeatureMetadata(
        name="log_return",
        category="Returns",
        description="Daily logarithmic return of adjusted close price.",
        formula="ln(Adj_Close_t / Adj_Close_{t-1})",
        warmup_period=1,
        leakage_safeguard="Uses current and previous day adjusted close only.",
    ),
    FeatureMetadata(
        name="return_1d",
        category="Returns",
        description="1-day simple return.",
        formula="(Adj_Close_t - Adj_Close_{t-1}) / Adj_Close_{t-1}",
        warmup_period=1,
        leakage_safeguard="Backward-looking 1-step return.",
    ),
    FeatureMetadata(
        name="return_2d",
        category="Returns",
        description="2-day cumulative historical return.",
        formula="(Adj_Close_t - Adj_Close_{t-2}) / Adj_Close_{t-2}",
        warmup_period=2,
        leakage_safeguard="Backward-looking 2-step return.",
    ),
    FeatureMetadata(
        name="return_5d",
        category="Returns",
        description="5-day cumulative historical return (1 trading week).",
        formula="(Adj_Close_t - Adj_Close_{t-5}) / Adj_Close_{t-5}",
        warmup_period=5,
        leakage_safeguard="Backward-looking 5-step return.",
    ),
    FeatureMetadata(
        name="return_10d",
        category="Returns",
        description="10-day cumulative historical return (2 trading weeks).",
        formula="(Adj_Close_t - Adj_Close_{t-10}) / Adj_Close_{t-10}",
        warmup_period=10,
        leakage_safeguard="Backward-looking 10-step return.",
    ),
    FeatureMetadata(
        name="return_20d",
        category="Returns",
        description="20-day cumulative historical return (approx. 1 trading month).",
        formula="(Adj_Close_t - Adj_Close_{t-20}) / Adj_Close_{t-20}",
        warmup_period=20,
        leakage_safeguard="Backward-looking 20-step return.",
    ),
    FeatureMetadata(
        name="return_lag_1",
        category="Lags",
        description="1-day return lagged by 1 session (observed at t-1).",
        formula="return_1d_{t-1}",
        warmup_period=2,
        leakage_safeguard="Strictly past return value.",
    ),
    FeatureMetadata(
        name="return_lag_2",
        category="Lags",
        description="1-day return lagged by 2 sessions (observed at t-2).",
        formula="return_1d_{t-2}",
        warmup_period=3,
        leakage_safeguard="Strictly past return value.",
    ),
    FeatureMetadata(
        name="return_lag_5",
        category="Lags",
        description="1-day return lagged by 5 sessions.",
        formula="return_1d_{t-5}",
        warmup_period=6,
        leakage_safeguard="Strictly past return value.",
    ),
    FeatureMetadata(
        name="return_lag_10",
        category="Lags",
        description="1-day return lagged by 10 sessions.",
        formula="return_1d_{t-10}",
        warmup_period=11,
        leakage_safeguard="Strictly past return value.",
    ),
    FeatureMetadata(
        name="return_lag_20",
        category="Lags",
        description="1-day return lagged by 20 sessions.",
        formula="return_1d_{t-20}",
        warmup_period=21,
        leakage_safeguard="Strictly past return value.",
    ),
    FeatureMetadata(
        name="rolling_std_5",
        category="Volatility",
        description="5-day rolling standard deviation of daily returns.",
        formula="std(return_1d, window=5, center=False)",
        warmup_period=5,
        leakage_safeguard="Uncentered historical rolling window.",
    ),
    FeatureMetadata(
        name="rolling_std_20",
        category="Volatility",
        description="20-day rolling standard deviation of daily returns.",
        formula="std(return_1d, window=20, center=False)",
        warmup_period=20,
        leakage_safeguard="Uncentered historical rolling window.",
    ),
    FeatureMetadata(
        name="SMA_20",
        category="Trend",
        description="20-day Simple Moving Average.",
        formula="mean(Adj_Close, window=20, center=False)",
        warmup_period=20,
        leakage_safeguard="Uncentered backward rolling mean.",
    ),
    FeatureMetadata(
        name="SMA_50",
        category="Trend",
        description="50-day Simple Moving Average (intermediate trend).",
        formula="mean(Adj_Close, window=50, center=False)",
        warmup_period=50,
        leakage_safeguard="Uncentered backward rolling mean.",
    ),
    FeatureMetadata(
        name="SMA_200",
        category="Trend",
        description="200-day Simple Moving Average (long-term macro trend).",
        formula="mean(Adj_Close, window=200, center=False)",
        warmup_period=200,
        leakage_safeguard="Uncentered backward rolling mean.",
    ),
    FeatureMetadata(
        name="EMA_12",
        category="Trend",
        description="12-day Exponential Moving Average (fast MACD component).",
        formula="EMA(Adj_Close, span=12)",
        warmup_period=12,
        leakage_safeguard="Recursive filter based strictly on t <= current.",
    ),
    FeatureMetadata(
        name="EMA_20",
        category="Trend",
        description="20-day Exponential Moving Average.",
        formula="EMA(Adj_Close, span=20)",
        warmup_period=20,
        leakage_safeguard="Recursive filter based strictly on t <= current.",
    ),
    FeatureMetadata(
        name="EMA_26",
        category="Trend",
        description="26-day Exponential Moving Average (slow MACD component).",
        formula="EMA(Adj_Close, span=26)",
        warmup_period=26,
        leakage_safeguard="Recursive filter based strictly on t <= current.",
    ),
    FeatureMetadata(
        name="EMA_50",
        category="Trend",
        description="50-day Exponential Moving Average.",
        formula="EMA(Adj_Close, span=50)",
        warmup_period=50,
        leakage_safeguard="Recursive filter based strictly on t <= current.",
    ),
    FeatureMetadata(
        name="RSI_14",
        category="Momentum",
        description="14-day Relative Strength Index (Wilder's smoothing).",
        formula="100 - (100 / (1 + AvgGain_14 / AvgLoss_14))",
        warmup_period=14,
        leakage_safeguard="Calculated recursively on past price differences.",
    ),
    FeatureMetadata(
        name="MACD_line",
        category="Momentum",
        description="Moving Average Convergence Divergence line.",
        formula="EMA_12 - EMA_26",
        warmup_period=26,
        leakage_safeguard="Difference between fast and slow historical EMAs.",
    ),
    FeatureMetadata(
        name="MACD_signal",
        category="Momentum",
        description="MACD Signal line (9-day EMA of MACD line).",
        formula="EMA(MACD_line, span=9)",
        warmup_period=34,
        leakage_safeguard="Exponential smoothing on historical MACD line.",
    ),
    FeatureMetadata(
        name="MACD_hist",
        category="Momentum",
        description="MACD Histogram (oscillator).",
        formula="MACD_line - MACD_signal",
        warmup_period=34,
        leakage_safeguard="Current difference between MACD line and signal.",
    ),
    FeatureMetadata(
        name="BB_upper_20",
        category="Volatility",
        description="Bollinger Upper Band (2 standard deviations above SMA 20).",
        formula="SMA_20 + 2 * std_20",
        warmup_period=20,
        leakage_safeguard="Strictly uncentered historical distribution.",
    ),
    FeatureMetadata(
        name="BB_middle_20",
        category="Volatility",
        description="Bollinger Middle Band (SMA 20).",
        formula="SMA_20",
        warmup_period=20,
        leakage_safeguard="Equal to SMA_20.",
    ),
    FeatureMetadata(
        name="BB_lower_20",
        category="Volatility",
        description="Bollinger Lower Band (2 standard deviations below SMA 20).",
        formula="SMA_20 - 2 * std_20",
        warmup_period=20,
        leakage_safeguard="Strictly uncentered historical distribution.",
    ),
    FeatureMetadata(
        name="BB_bandwidth_20",
        category="Volatility",
        description="Bollinger Bandwidth percentage spread.",
        formula="(BB_upper_20 - BB_lower_20) / BB_middle_20",
        warmup_period=20,
        leakage_safeguard="Relative width of volatility envelope.",
    ),
    FeatureMetadata(
        name="ATR_14",
        category="Volatility",
        description="14-day Average True Range.",
        formula="mean(max(H-L, |H-C_{t-1}|, |L-C_{t-1}|), window=14)",
        warmup_period=14,
        leakage_safeguard="Calculated using previous close and current bar range.",
    ),
    FeatureMetadata(
        name="volume_change",
        category="Volume",
        description="1-day percentage change in traded volume.",
        formula="(Volume_t - Volume_{t-1}) / Volume_{t-1}",
        warmup_period=1,
        leakage_safeguard="Backward-looking volume change.",
    ),
    FeatureMetadata(
        name="volume_SMA_20",
        category="Volume",
        description="20-day Simple Moving Average of traded volume.",
        formula="mean(Volume, window=20, center=False)",
        warmup_period=20,
        leakage_safeguard="Uncentered historical volume average.",
    ),
    FeatureMetadata(
        name="volume_std_20",
        category="Volume",
        description="20-day standard deviation of traded volume.",
        formula="std(Volume, window=20, center=False)",
        warmup_period=20,
        leakage_safeguard="Uncentered volume dispersion.",
    ),
    FeatureMetadata(
        name="benchmark_nifty_return",
        category="Market Context",
        description="Daily return of NIFTY 50 (^NSEI) on aligned trading date.",
        formula="(NIFTY_t - NIFTY_{t-1}) / NIFTY_{t-1}",
        warmup_period=1,
        leakage_safeguard="Date-aligned return of broad market index at time t.",
    ),
    FeatureMetadata(
        name="benchmark_sensex_return",
        category="Market Context",
        description="Daily return of BSE SENSEX (^BSESN) on aligned trading date.",
        formula="(SENSEX_t - SENSEX_{t-1}) / SENSEX_{t-1}",
        warmup_period=1,
        leakage_safeguard="Date-aligned return of SENSEX index at time t.",
    ),
    FeatureMetadata(
        name="benchmark_vix_change",
        category="Market Context",
        description="Daily absolute change in India VIX (^INDIAVIX).",
        formula="VIX_t - VIX_{t-1}",
        warmup_period=1,
        leakage_safeguard="Date-aligned change in implied volatility index.",
    ),
]


class FeatureEngineer:
    """
    Computes technical indicators and targets with strict leakage prevention.
    """

    def __init__(self, horizons: Optional[List[int]] = None) -> None:
        self.horizons = horizons or config.FORECAST_HORIZONS

    def compute_features(
        self,
        equity_df: pd.DataFrame,
        nifty_df: Optional[pd.DataFrame] = None,
        sensex_df: Optional[pd.DataFrame] = None,
        vix_df: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Compute full feature set from processed equity and benchmark data.
        """
        if equity_df is None or equity_df.empty:
            raise ValueError("Input equity DataFrame is empty or None.")

        # Ensure chronological ordering
        df = equity_df.copy()
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(by="Date", ascending=True).reset_index(drop=True)

        close = df["Close"].astype(float)
        adj_close = df["Adj_Close"].astype(float)
        high = df["High"].astype(float)
        low = df["Low"].astype(float)
        volume = df["Volume"].astype(float)

        # 1. Returns and Lags
        df["return_1d"] = adj_close.pct_change(1)
        df["log_return"] = np.log(adj_close / adj_close.shift(1))
        df["return_2d"] = adj_close.pct_change(2)
        df["return_5d"] = adj_close.pct_change(5)
        df["return_10d"] = adj_close.pct_change(10)
        df["return_20d"] = adj_close.pct_change(20)

        # Lagged 1-day returns (observed at t-1, t-2, t-5, t-10, t-20)
        for lag in [1, 2, 5, 10, 20]:
            df[f"return_lag_{lag}"] = df["return_1d"].shift(lag)

        # 2. Rolling Returns Volatility
        df["rolling_std_5"] = df["return_1d"].rolling(window=5, center=False).std()
        df["rolling_std_20"] = df["return_1d"].rolling(window=20, center=False).std()

        # 3. Simple Moving Averages (SMA)
        for period in [20, 50, 200]:
            df[f"SMA_{period}"] = adj_close.rolling(window=period, center=False).mean()

        # 4. Exponential Moving Averages (EMA)
        for period in [12, 20, 26, 50]:
            df[f"EMA_{period}"] = adj_close.ewm(span=period, adjust=False).mean()

        # 5. Relative Strength Index (RSI 14) — Wilder's Smoothing
        delta = adj_close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(com=13, adjust=False).mean()
        avg_loss = loss.ewm(com=13, adjust=False).mean()
        rs = avg_gain / avg_loss.replace(0, np.nan)
        df["RSI_14"] = 100 - (100 / (1 + rs))
        df["RSI_14"] = df["RSI_14"].fillna(50.0)  # Safe midpoint fallback if zero loss/gain

        # 6. MACD (12, 26, 9)
        df["MACD_line"] = df["EMA_12"] - df["EMA_26"]
        df["MACD_signal"] = df["MACD_line"].ewm(span=9, adjust=False).mean()
        df["MACD_hist"] = df["MACD_line"] - df["MACD_signal"]

        # 7. Bollinger Bands (20 periods, 2 standard deviations)
        df["BB_middle_20"] = df["SMA_20"]
        std_20 = adj_close.rolling(window=20, center=False).std()
        df["BB_upper_20"] = df["BB_middle_20"] + (2.0 * std_20)
        df["BB_lower_20"] = df["BB_middle_20"] - (2.0 * std_20)
        df["BB_bandwidth_20"] = (df["BB_upper_20"] - df["BB_lower_20"]) / df["BB_middle_20"].replace(0, np.nan)

        # 8. Average True Range (ATR 14)
        prev_close = close.shift(1)
        tr1 = high - low
        tr2 = (high - prev_close).abs()
        tr3 = (low - prev_close).abs()
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df["ATR_14"] = true_range.rolling(window=14, center=False).mean()

        # 9. Volume Statistics
        df["volume_change"] = volume.pct_change(1).replace([np.inf, -np.inf], 0.0)
        df["volume_SMA_20"] = volume.rolling(window=20, center=False).mean()
        df["volume_std_20"] = volume.rolling(window=20, center=False).std()

        # 10. Benchmark Alignments (Strict date matching, zero lookahead)
        df["Date_str"] = df["Date"].dt.strftime("%Y-%m-%d")

        if nifty_df is not None and not nifty_df.empty:
            n_df = nifty_df.copy()
            n_df["Date_str"] = pd.to_datetime(n_df["Date"]).dt.strftime("%Y-%m-%d")
            n_df["benchmark_nifty_return"] = n_df["Adj_Close"].astype(float).pct_change(1)
            n_map = dict(zip(n_df["Date_str"], n_df["benchmark_nifty_return"]))
            df["benchmark_nifty_return"] = df["Date_str"].map(n_map).fillna(0.0)
        else:
            df["benchmark_nifty_return"] = 0.0

        if sensex_df is not None and not sensex_df.empty:
            s_df = sensex_df.copy()
            s_df["Date_str"] = pd.to_datetime(s_df["Date"]).dt.strftime("%Y-%m-%d")
            s_df["benchmark_sensex_return"] = s_df["Adj_Close"].astype(float).pct_change(1)
            s_map = dict(zip(s_df["Date_str"], s_df["benchmark_sensex_return"]))
            df["benchmark_sensex_return"] = df["Date_str"].map(s_map).fillna(0.0)
        else:
            df["benchmark_sensex_return"] = 0.0

        if vix_df is not None and not vix_df.empty:
            v_df = vix_df.copy()
            v_df["Date_str"] = pd.to_datetime(v_df["Date"]).dt.strftime("%Y-%m-%d")
            v_df["benchmark_vix_change"] = v_df["Adj_Close"].astype(float).diff(1)
            v_map = dict(zip(v_df["Date_str"], v_df["benchmark_vix_change"]))
            df["benchmark_vix_change"] = df["Date_str"].map(v_map).fillna(0.0)
        else:
            df["benchmark_vix_change"] = 0.0

        df = df.drop(columns=["Date_str"])

        # 11. Multi-Horizon Targets (Explicitly separated from features)
        # Note: Targets use FUTURE values at t+h, shifted backward by -h.
        # The trailing h rows will legitimately have NaN targets because future data has not occurred.
        for h in self.horizons:
            future_price = adj_close.shift(-h)
            df[f"target_price_{h}d"] = future_price
            df[f"target_return_{h}d"] = (future_price - adj_close) / adj_close
            df[f"target_direction_{h}d"] = (df[f"target_return_{h}d"] > 0).astype(float)

        # Standardize Date column back to YYYY-MM-DD string
        df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")

        return df

    def save_feature_dictionary(self, output_path: Optional[Path] = None) -> Path:
        """Persist feature metadata dictionary to markdown."""
        path = output_path or (config.METADATA_DIR / "feature_dictionary.md")
        lines = [
            "# StockVision AI — Feature Engineering Dictionary",
            "",
            "## Methodology & Leakage Prevention",
            "1. **Uncentered Rolling Windows:** All moving averages, standard deviations, and indicators use strictly past bars (`center=False`).",
            "2. **Lookahead Isolation:** Every feature computed for session $t$ strictly uses information available at or before session $t$.",
            "3. **Dual Price Series:** Continuous indicators (returns, SMA, EMA, RSI, MACD, Bollinger Bands) use dividend/split-adjusted prices (`Adj_Close`) to prevent artificial split gap distortions.",
            "4. **Explicit Target Definitions:** Targets for horizon $h$ ($h \\in \\{1, 5, 20\\}$ trading days) are strictly defined as:",
            "   - `target_price_{h}d`: Continuous adjusted closing price at $t+h$.",
            "   - `target_return_{h}d`: Fractional price change from $t$ to $t+h$, $(P_{t+h} - P_t) / P_t$.",
            "   - `target_direction_{h}d`: Binary classification label (1 if $target\\_return_{h}d > 0$ else 0).",
            "",
            "## Catalog of Engineered Features",
            "| Feature Column | Category | Description | Mathematical Formula | Warm-up Bars | Leakage Safeguard |",
            "|---|---|---|---|---|---|",
        ]
        for f in FEATURE_REGISTRY:
            lines.append(
                f"| `{f.name}` | {f.category} | {f.description} | `{f.formula}` | {f.warmup_period} | {f.leakage_safeguard} |"
            )

        with open(path, "w", encoding="utf-8") as file:
            file.write("\n".join(lines))

        # Also save JSON metadata
        json_path = config.METADATA_DIR / "feature_dictionary.json"
        with open(json_path, "w", encoding="utf-8") as jfile:
            json.dump([asdict(f) for f in FEATURE_REGISTRY], jfile, indent=2)

        return path


def process_and_save_all_features() -> Dict[str, Path]:
    """
    Computes and saves features for all available processed equity datasets.
    """
    engineer = FeatureEngineer()
    engineer.save_feature_dictionary()

    # Load benchmarks
    nifty_df = pd.read_csv(config.PROCESSED_DATA_DIR / "INDEX_NSEI_processed.csv") if (config.PROCESSED_DATA_DIR / "INDEX_NSEI_processed.csv").exists() else None
    sensex_df = pd.read_csv(config.PROCESSED_DATA_DIR / "INDEX_BSESN_processed.csv") if (config.PROCESSED_DATA_DIR / "INDEX_BSESN_processed.csv").exists() else None
    vix_df = pd.read_csv(config.PROCESSED_DATA_DIR / "INDEX_INDIAVIX_processed.csv") if (config.PROCESSED_DATA_DIR / "INDEX_INDIAVIX_processed.csv").exists() else None

    saved_paths: Dict[str, Path] = {}

    for sym in config.DEFAULT_EQUITIES.keys():
        clean_name = sym.replace(".", "_")
        proc_file = config.PROCESSED_DATA_DIR / f"{clean_name}_processed.csv"
        if not proc_file.exists():
            logger.warning(f"No processed data found for {sym}, skipping feature generation.")
            continue

        raw_equity_df = pd.read_csv(proc_file)
        feature_df = engineer.compute_features(
            equity_df=raw_equity_df,
            nifty_df=nifty_df,
            sensex_df=sensex_df,
            vix_df=vix_df,
        )

        out_file = config.PROCESSED_DATA_DIR / f"{clean_name}_features.csv"
        feature_df.to_csv(out_file, index=False)
        saved_paths[sym] = out_file
        logger.info(f"Generated {len(feature_df)} feature rows for {sym} -> {out_file}")

    return saved_paths
