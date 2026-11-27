"""
StockVision AI — Base Market Data Provider Interface
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Defines the abstract interface for market data providers. This abstraction ensures
that alternative official, licensed, or institutional market data providers (e.g. NSE API,
Bloomberg, Refinitiv) can be added without modifying downstream application logic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd


class DownloadStatus(str, Enum):
    SUCCESS = "SUCCESS"
    FAILED = "FAILED"
    PARTIAL = "PARTIAL"
    UNAVAILABLE = "UNAVAILABLE"


@dataclass
class DownloadResult:
    """Stores the outcome of a symbol download attempt."""
    symbol: str
    status: DownloadStatus
    provider: str
    retrieval_timestamp: str
    row_count: int = 0
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    raw_path: Optional[str] = None
    processed_path: Optional[str] = None
    error_message: Optional[str] = None
    validation_issues: List[str] = field(default_factory=list)


class BaseMarketDataProvider(ABC):
    """Abstract Base Class for historical market data retrieval."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Name of the data provider."""
        pass

    @property
    @abstractmethod
    def is_official_api(self) -> bool:
        """Indicates whether this is an official exchange API or an educational adapter."""
        pass

    @abstractmethod
    def fetch_historical(
        self,
        symbol: str,
        period: str = "10y",
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Fetch raw historical data for a symbol.
        
        Returns:
            pd.DataFrame with standardized columns:
            [Open, High, Low, Close, Adj Close, Volume, Dividends, Stock Splits]
            indexed by Date (chronologically ordered).
        """
        pass

    @abstractmethod
    def verify_availability(self, symbol: str) -> bool:
        """Check whether a symbol is valid and has available quote data."""
        pass
