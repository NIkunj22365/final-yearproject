"""
StockVision AI — UI Utility & Caching Helpers
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import streamlit as st

import config
from src.data.pipeline import DataPipeline


def apply_custom_theme() -> None:
    """
    Applies professional financial analytics UI styling:
    high contrast, clean typography, crisp borders, and zero decorative gradients.
    """
    st.markdown(
        """
        <style>
        /* Base typography & layout adjustments */
        html, body, [class*="css"] {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        }
        
        /* Metric container styling */
        div[data-testid="stMetric"] {
            background-color: var(--background-secondary, rgba(128, 128, 128, 0.05));
            border: 1px solid var(--border-color, rgba(128, 128, 128, 0.2));
            border-radius: 4px;
            padding: 12px 16px;
            margin-bottom: 8px;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.82rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.5px;
            opacity: 0.85;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.45rem;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
        }
        
        /* Card & Expander borders */
        div[data-testid="stExpander"] {
            border: 1px solid var(--border-color, rgba(128, 128, 128, 0.2));
            border-radius: 4px;
            margin-top: 8px;
            margin-bottom: 8px;
        }
        
        /* Tab styling */
        button[data-baseweb="tab"] {
            font-weight: 600;
            padding: 8px 16px;
        }
        
        /* Badge styling */
        .stockvision-badge {
            display: inline-block;
            padding: 2px 8px;
            font-size: 0.75rem;
            font-weight: 600;
            border-radius: 3px;
            border: 1px solid rgba(128, 128, 128, 0.3);
            margin-right: 6px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_academic_disclaimer() -> None:
    """Renders the mandatory academic project disclaimer."""
    st.warning(
        f"⚠️ **Academic Notice**: {config.PROJECT_DISCLAIMER} "
        "Strictly an educational market analytics application. Not investment advice, a broker, "
        "or a trading execution system."
    )


def render_sidebar_header_and_footer(active_phase: str = "Phase H Complete") -> None:
    """Renders consistent sidebar navigation, universe list, and project metadata."""
    with st.sidebar:
        st.markdown(f"### 📈 {config.PROJECT_TITLE}")
        st.caption("Time-Series & ML Market Analytics")
        st.markdown("---")
        
        st.markdown("**Monitored Universe**")
        with st.expander("Equities (NSE)", expanded=False):
            for sym, info in config.DEFAULT_EQUITIES.items():
                st.markdown(f"• **`{sym}`** — *{info.name}*")
        
        with st.expander("Benchmarks", expanded=False):
            for sym, info in config.DEFAULT_BENCHMARKS.items():
                st.markdown(f"• **`{sym}`** — *{info.name}*")
                
        st.markdown("---")
        st.caption(f"Environment: **{config.APP_ENV}**")
        st.caption(f"Status: **{active_phase}**")
        st.caption("Data Mode: **Real Yahoo Finance Data**")


@st.cache_data(ttl=600, show_spinner=False)
def load_cached_inventory() -> List[Dict[str, Any]]:
    """Loads and caches the dataset inventory report."""
    return DataPipeline.load_inventory()


@st.cache_data(ttl=600, show_spinner=False)
def load_cached_stock_data(symbol: str) -> Optional[pd.DataFrame]:
    """Loads and caches processed historical OHLCV data for an asset."""
    df = DataPipeline.load_processed_data(symbol)
    if df is not None and not df.empty and "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values(by="Date", ascending=True).reset_index(drop=True)
    return df


@st.cache_data(ttl=600, show_spinner=False)
def load_cached_features(symbol: str) -> Optional[pd.DataFrame]:
    """Loads and caches the engineered feature matrix for an equity."""
    clean_sym = symbol.replace(".", "_")
    feat_file = config.PROCESSED_DATA_DIR / f"{clean_sym}_features.csv"
    if not feat_file.exists():
        return None
    try:
        df = pd.read_csv(feat_file)
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.sort_values(by="Date", ascending=True).reset_index(drop=True)
        return df
    except Exception:
        return None


@st.cache_data(ttl=600, show_spinner=False)
def load_cached_eval_results() -> Dict[str, Any]:
    """Loads and caches the multi-model evaluation benchmark results."""
    eval_file = config.MODELS_DIR / "evaluation_results.json"
    if not eval_file.exists():
        return {}
    try:
        with open(eval_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


@st.cache_data(ttl=600, show_spinner=False)
def load_cached_training_registry() -> Dict[str, Any]:
    """Loads and caches the training registry."""
    reg_file = config.MODELS_DIR / "training_registry.json"
    if not reg_file.exists():
        return {}
    try:
        with open(reg_file, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


@st.cache_resource(show_spinner=False)
def load_cached_model(
    model_name: str, symbol: str, horizon: int
) -> Tuple[Optional[Any], Optional[Dict[str, Any]], Optional[str]]:
    """
    Loads and caches trained model artifacts and associated metadata.
    Returns (model_instance, metadata_dict, error_message).
    """
    clean_sym = symbol.replace(".", "_")

    if model_name == "ARIMA":
        from src.models.arima_model import ARIMAForecastModel
        prefix, ext, model_cls = "arima", "joblib", ARIMAForecastModel
    elif model_name == "RandomForest":
        from src.models.random_forest_model import RandomForestForecastModel
        prefix, ext, model_cls = "rf", "joblib", RandomForestForecastModel
    elif model_name == "XGBoost":
        from src.models.xgboost_model import XGBoostForecastModel
        prefix, ext, model_cls = "xgb", "joblib", XGBoostForecastModel
    elif model_name == "LSTM":
        from src.models.recurrent_models import LSTMForecastModel
        prefix, ext, model_cls = "lstm", "keras", LSTMForecastModel
    elif model_name == "GRU":
        from src.models.recurrent_models import GRUForecastModel
        prefix, ext, model_cls = "gru", "keras", GRUForecastModel
    else:
        return None, None, f"Unsupported model architecture: {model_name}"
    model_file = config.MODELS_DIR / f"{prefix}_{clean_sym}_{horizon}d.{ext}"
    meta_file = config.MODELS_DIR / f"{prefix}_{clean_sym}_{horizon}d_meta.json"

    if not model_file.exists() or not meta_file.exists():
        return None, None, f"Artifact not found on disk: {model_file.name}"

    try:
        with open(meta_file, "r", encoding="utf-8") as mf:
            metadata = json.load(mf)
        model = model_cls.load(model_file)
        return model, metadata, None
    except Exception as exc:
        return None, None, f"Failed loading {model_name} artifact: {exc}"


def compute_quote_summary(symbol: str) -> Dict[str, Any]:
    """
    Extracts strictly verified latest market metrics for an asset without fabrication.
    If unavailable or fewer than 2 rows exist, returns cleanly marked fields.
    """
    df = load_cached_stock_data(symbol)
    if df is None or df.empty or len(df) < 1:
        return {
            "symbol": symbol,
            "is_available": False,
            "row_count": 0,
            "latest_date": "—",
            "latest_price": None,
            "prev_price": None,
            "change_inr": None,
            "change_pct": None,
            "high_52w": None,
            "low_52w": None,
            "latest_volume": None,
            "avg_volume_20": None,
            "status_text": "Unavailable (0 records collected)",
        }

    latest_row = df.iloc[-1]
    latest_price = float(latest_row.get("Adj_Close", latest_row.get("Close", np.nan)))
    latest_date = pd.to_datetime(latest_row["Date"]).strftime("%Y-%m-%d")
    latest_vol = int(latest_row.get("Volume", 0))

    # Daily change
    if len(df) >= 2:
        prev_row = df.iloc[-2]
        prev_price = float(prev_row.get("Adj_Close", prev_row.get("Close", np.nan)))
        change_inr = latest_price - prev_price
        change_pct = (change_inr / prev_price) * 100.0 if prev_price != 0 else 0.0
    else:
        prev_price = None
        change_inr = None
        change_pct = None

    # 52-week (approx 252 trading sessions) High / Low
    window_52w = df.tail(252)
    price_col = "Adj_Close" if "Adj_Close" in df.columns else "Close"
    high_52w = float(window_52w[price_col].max())
    low_52w = float(window_52w[price_col].min())

    # 20-day average volume
    avg_vol_20 = float(df.tail(20)["Volume"].mean()) if "Volume" in df.columns else None

    return {
        "symbol": symbol,
        "is_available": True,
        "row_count": len(df),
        "latest_date": latest_date,
        "latest_price": latest_price,
        "prev_price": prev_price,
        "change_inr": change_inr,
        "change_pct": change_pct,
        "high_52w": high_52w,
        "low_52w": low_52w,
        "latest_volume": latest_vol,
        "avg_volume_20": avg_vol_20,
        "status_text": "Active & Verified",
    }
