"""
StockVision AI — Central Configuration Module
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Defines the stock universe, benchmark tickers, storage paths, model horizons,
and application defaults. All settings are centralized here to prevent scattering.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, NamedTuple
from dotenv import load_dotenv

# Load optional .env file
load_dotenv()

# --- Project Paths ---
PROJECT_ROOT: Path = Path(__file__).resolve().parent

DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
NEWS_DATA_DIR: Path = DATA_DIR / "news"
METADATA_DIR: Path = DATA_DIR / "metadata"

ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"
MODELS_DIR: Path = ARTIFACTS_DIR / "models"
SCALERS_DIR: Path = ARTIFACTS_DIR / "scalers"

REPORTS_DIR: Path = PROJECT_ROOT / "reports"
DOCS_DIR: Path = PROJECT_ROOT / "docs"

# Ensure all expected directory structures exist
for directory in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    NEWS_DATA_DIR,
    METADATA_DIR,
    MODELS_DIR,
    SCALERS_DIR,
    REPORTS_DIR,
    DOCS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)


# --- Universe Definitions ---
class EquityInfo(NamedTuple):
    symbol: str
    name: str
    sector: str


class BenchmarkInfo(NamedTuple):
    symbol: str
    name: str
    category: str


# Initial Stock Universe (National Stock Exchange of India - NSE)
DEFAULT_EQUITIES: Dict[str, EquityInfo] = {
    "RELIANCE.NS": EquityInfo("RELIANCE.NS", "Reliance Industries Limited", "Energy & Conglomerate"),
    "TCS.NS": EquityInfo("TCS.NS", "Tata Consultancy Services Limited", "Information Technology"),
    "INFY.NS": EquityInfo("INFY.NS", "Infosys Limited", "Information Technology"),
    "HDFCBANK.NS": EquityInfo("HDFCBANK.NS", "HDFC Bank Limited", "Financial Services"),
    "TATAMOTORS.NS": EquityInfo("TATAMOTORS.NS", "Tata Motors Limited", "Automotive"),
}

# Configured Benchmark & Market Volatility Symbols
DEFAULT_BENCHMARKS: Dict[str, BenchmarkInfo] = {
    "^NSEI": BenchmarkInfo("^NSEI", "NIFTY 50", "Broad Market Index"),
    "^BSESN": BenchmarkInfo("^BSESN", "BSE SENSEX", "Broad Market Index"),
    "^INDIAVIX": BenchmarkInfo("^INDIAVIX", "India VIX", "Volatility Index"),
}

# --- Forecasting & Time-Series Parameters ---
# Forecast horizons strictly measured in TRADING DAYS (not calendar days)
FORECAST_HORIZONS: List[int] = [1, 5, 20]

# Default historical data target (years)
DEFAULT_HISTORY_YEARS: int = 5

# Chronological split proportions (Train / Validation / Test)
DEFAULT_SPLIT_RATIOS = {
    "train": 0.70,
    "validation": 0.15,
    "test": 0.15,
}

# Reproducibility Seed
RANDOM_SEED: int = 42

# --- Academic & Legal Disclaimers ---
PROJECT_TITLE: str = "StockVision AI"
PROJECT_SUBTITLE: str = "Stock Price Prediction Using Time-Series Analysis and Machine Learning"
PROJECT_DISCLAIMER: str = (
    "DISCLAIMER: StockVision AI is an academic educational project. "
    "All outputs, forecasts, backtests, and technical indicators are produced solely "
    "for educational and research purposes. This system is NOT investment advice, "
    "a broker, or a trade execution mechanism. Do not trade real capital based on these outputs."
)

# --- Environment & API Settings ---
APP_ENV: str = os.getenv("APP_ENV", "development")
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
NEWS_API_KEY: str | None = os.getenv("NEWS_API_KEY")
FINNHUB_API_KEY: str | None = os.getenv("FINNHUB_API_KEY")
