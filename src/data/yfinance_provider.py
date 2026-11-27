"""
StockVision AI — YFinance Market Data Provider Adapter
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

LEGAL & ACADEMIC NOTICE:
yfinance is an unofficial Yahoo Finance interface and scraper, NOT an official
National Stock Exchange of India (NSE) API. Its usage is strictly for educational,
academic, and non-commercial research purposes. Review Yahoo Finance and NSE terms
of service and redistribution restrictions before commercial deployment.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Optional
import pandas as pd

from src.data.base_provider import BaseMarketDataProvider

logger = logging.getLogger(__name__)


# Ticker alias mapping for corporate actions & restructuring on Yahoo Finance
TICKER_ALIASES: dict[str, str] = {
    # Tata Motors post-demerger continuous historical series on NSE
    "TATAMOTORS.NS": "TMPV.NS",
}


class YFinanceProvider(BaseMarketDataProvider):
    """
    Adapter implementing BaseMarketDataProvider via yfinance.
    Captures both raw Close and adjusted Close (Adj Close), Dividends, and Stock Splits.
    """

    def __init__(self, timeout: int = 15) -> None:
        self.timeout = timeout

    @property
    def provider_name(self) -> str:
        return "yfinance (Yahoo Finance - Unofficial)"

    @property
    def is_official_api(self) -> bool:
        return False

    def fetch_historical(
        self,
        symbol: str,
        period: str = "10y",
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Fetch historical price records for a ticker symbol.

        Args:
            symbol: Ticker symbol (e.g. 'RELIANCE.NS', '^NSEI')
            period: Target history window (e.g. '10y', '5y')
            start: Optional explicit start date (YYYY-MM-DD)
            end: Optional explicit end date (YYYY-MM-DD)

        Returns:
            pd.DataFrame with standard columns or empty DataFrame if unavailable.
        """
        retrieval_time = datetime.now(timezone.utc).isoformat()
        fetch_symbol = TICKER_ALIASES.get(symbol, symbol)
        if fetch_symbol != symbol:
            logger.info(f"Retrieving historical data for {symbol} via alias {fetch_symbol} (period={period})...")
        else:
            logger.info(f"Retrieving historical data for {symbol} via yfinance (period={period})...")

        try:
            import yfinance as yf
            ticker_obj = yf.Ticker(fetch_symbol)
            if start and end:
                df = ticker_obj.history(
                    start=start,
                    end=end,
                    auto_adjust=False,
                    timeout=self.timeout,
                )
            else:
                df = ticker_obj.history(
                    period=period,
                    auto_adjust=False,
                    timeout=self.timeout,
                )

            if df is None or df.empty:
                logger.warning(f"No records returned for symbol: {symbol}")
                return pd.DataFrame()

            # Ensure expected columns exist
            expected_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
            for col in expected_cols:
                if col not in df.columns:
                    # In some benchmark symbols, Adj Close may equal Close if not supplied
                    if col == "Adj Close" and "Close" in df.columns:
                        df["Adj Close"] = df["Close"]
                    else:
                        df[col] = float("nan")

            if "Dividends" not in df.columns:
                df["Dividends"] = 0.0
            if "Stock Splits" not in df.columns:
                df["Stock Splits"] = 0.0

            # Attach provenance metadata as DataFrame attributes
            df.attrs["symbol"] = symbol
            df.attrs["provider"] = self.provider_name
            df.attrs["is_official"] = self.is_official_api
            df.attrs["retrieval_timestamp"] = retrieval_time

            return df

        except Exception as exc:
            logger.error(f"Error fetching data for {symbol} from yfinance: {exc}")
            raise RuntimeError(f"yfinance retrieval error for {symbol}: {exc}") from exc

    def verify_availability(self, symbol: str) -> bool:
        """Check if symbol returns at least 1 recent trading day."""
        try:
            import yfinance as yf
            fetch_symbol = TICKER_ALIASES.get(symbol, symbol)
            t = yf.Ticker(fetch_symbol)
            df = t.history(period="5d", timeout=self.timeout)
            return df is not None and not df.empty
        except Exception:
            return False
