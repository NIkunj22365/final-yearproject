"""
StockVision AI — Historical Backtesting & Simulation Package
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.
"""

from src.backtesting.engine import (
    BacktestConfig,
    BacktestEngine,
    BacktestResult,
    BaseStrategy,
    MACrossoverStrategy,
    RSIMeanReversionStrategy,
    Trade,
)

__all__ = [
    "BacktestConfig",
    "BacktestEngine",
    "BacktestResult",
    "BaseStrategy",
    "MACrossoverStrategy",
    "RSIMeanReversionStrategy",
    "Trade",
]
