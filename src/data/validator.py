"""
StockVision AI — Market Data Validation Engine
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Enforces strict time-series integrity:
1. Chronological order verification.
2. Duplicate timestamp detection.
3. OHLC boundary logic (High >= Low, High >= Open, High >= Close, Low <= Open, Low <= Close).
4. Non-negative price and volume constraints.
5. Incomplete/partial row auditing without synthetic gap-filling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd


@dataclass
class ValidationReport:
    symbol: str
    is_valid: bool
    initial_rows: int
    clean_rows: int
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    missing_values: Dict[str, int] = field(default_factory=dict)
    duplicate_dates_count: int = 0
    invalid_ohlc_count: int = 0
    negative_values_count: int = 0
    dropped_trailing_incomplete: int = 0
    issues: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return asdict(self)


class DataValidator:
    """Validates and cleans time-series market data with zero synthetic row generation."""

    REQUIRED_COLS = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]

    def validate_and_clean(
        self,
        df: pd.DataFrame,
        symbol: str,
        provider: str = "yfinance",
        retrieval_timestamp: Optional[str] = None,
    ) -> Tuple[pd.DataFrame, ValidationReport]:
        """
        Validates schema, boundaries, and chronological ordering.

        Returns:
            Tuple of (cleaned_df, validation_report).
        """
        issues: List[str] = []
        if df is None or df.empty:
            issues.append(f"No records provided for {symbol}.")
            report = ValidationReport(
                symbol=symbol,
                is_valid=False,
                initial_rows=0,
                clean_rows=0,
                issues=issues,
            )
            return pd.DataFrame(), report

        initial_rows = len(df)
        work_df = df.copy()

        # 1. Normalize Date Column / Index
        if "Date" not in work_df.columns:
            if isinstance(work_df.index, pd.DatetimeIndex):
                work_df = work_df.reset_index()
                # If reset_index created a column named 'Date' or 'index'
                if "Date" not in work_df.columns and "index" in work_df.columns:
                    work_df.rename(columns={"index": "Date"}, inplace=True)
            else:
                issues.append("DataFrame lacks a DatetimeIndex or Date column.")
                return pd.DataFrame(), ValidationReport(
                    symbol=symbol, is_valid=False, initial_rows=initial_rows, clean_rows=0, issues=issues
                )

        # Standardize Date to datetime without timezone offset for clean daily alignment
        work_df["Date"] = pd.to_datetime(work_df["Date"], errors="coerce")
        if work_df["Date"].dt.tz is not None:
            work_df["Date"] = work_df["Date"].dt.tz_convert(None)

        # Drop any rows where Date could not be parsed
        invalid_dates = work_df["Date"].isna().sum()
        if invalid_dates > 0:
            issues.append(f"Found and dropped {invalid_dates} unparseable Date rows.")
            work_df = work_df.dropna(subset=["Date"])

        # 2. Check Schema
        missing_cols = [c for c in self.REQUIRED_COLS if c not in work_df.columns]
        if missing_cols:
            issues.append(f"Schema violation: missing required columns: {missing_cols}")
            return pd.DataFrame(), ValidationReport(
                symbol=symbol, is_valid=False, initial_rows=initial_rows, clean_rows=0, issues=issues
            )

        # 3. Detect & Remove Duplicate Dates
        duplicate_dates_count = work_df.duplicated(subset=["Date"]).sum()
        if duplicate_dates_count > 0:
            issues.append(f"Detected {duplicate_dates_count} duplicate Date timestamps. Keeping latest occurrence.")
            work_df = work_df.drop_duplicates(subset=["Date"], keep="last")

        # 4. Strict Chronological Ordering
        if not work_df["Date"].is_monotonic_increasing:
            issues.append("Data was not in chronological order. Sorted ascending by Date.")
            work_df = work_df.sort_values(by="Date", ascending=True).reset_index(drop=True)
        else:
            work_df = work_df.reset_index(drop=True)

        # 5. Handle Incomplete Trailing Rows (e.g. today's active session returning NaNs)
        dropped_trailing = 0
        while len(work_df) > 0 and work_df.iloc[-1][["Open", "High", "Low", "Close"]].isna().any():
            work_df = work_df.iloc[:-1].reset_index(drop=True)
            dropped_trailing += 1

        if dropped_trailing > 0:
            issues.append(f"Dropped {dropped_trailing} trailing incomplete intraday observation(s) with missing OHLC.")

        # 6. Audit Missing Values in OHLCV
        missing_dict: Dict[str, int] = {}
        for col in self.REQUIRED_COLS:
            cnt = int(work_df[col].isna().sum())
            if cnt > 0:
                missing_dict[col] = cnt
                issues.append(f"Column '{col}' has {cnt} missing/NaN values.")

        # 7. Validate Non-Negativity
        negative_cnt = 0
        numeric_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
        for col in numeric_cols:
            neg_mask = work_df[col] < 0
            cnt = int(neg_mask.sum())
            if cnt > 0:
                negative_cnt += cnt
                issues.append(f"Column '{col}' contains {cnt} impossible negative values.")

        # 8. Check Invalid OHLC Relationships
        invalid_high_low = (work_df["High"] < work_df["Low"]).sum()
        invalid_high_open = (work_df["High"] < work_df["Open"]).sum()
        invalid_high_close = (work_df["High"] < work_df["Close"]).sum()
        invalid_low_open = (work_df["Low"] > work_df["Open"]).sum()
        invalid_low_close = (work_df["Low"] > work_df["Close"]).sum()

        invalid_ohlc_total = int(
            invalid_high_low + invalid_high_open + invalid_high_close + invalid_low_open + invalid_low_close
        )
        if invalid_ohlc_total > 0:
            issues.append(
                f"Detected {invalid_ohlc_total} invalid OHLC relationship violations (e.g., High < Low or Low > Open/Close)."
            )

        # Standardize output schema: Clean column names with clear basis
        # Raw prices in Close, Dividend/Split-adjusted continuous prices in Adj_Close
        clean_df = pd.DataFrame()
        clean_df["Date"] = work_df["Date"].dt.strftime("%Y-%m-%d")
        clean_df["Open"] = work_df["Open"].astype(float)
        clean_df["High"] = work_df["High"].astype(float)
        clean_df["Low"] = work_df["Low"].astype(float)
        clean_df["Close"] = work_df["Close"].astype(float)
        clean_df["Adj_Close"] = work_df["Adj Close"].astype(float)
        clean_df["Volume"] = work_df["Volume"].astype(np.int64 if work_df["Volume"].notna().all() else float)

        clean_df["Dividends"] = work_df["Dividends"].astype(float) if "Dividends" in work_df.columns else 0.0
        clean_df["Stock_Splits"] = work_df["Stock Splits"].astype(float) if "Stock Splits" in work_df.columns else 0.0
        clean_df["Symbol"] = symbol
        clean_df["Provider"] = provider
        clean_df["Retrieval_Timestamp"] = (
            retrieval_timestamp
            if retrieval_timestamp
            else getattr(df, "attrs", {}).get("retrieval_timestamp", datetime.now(timezone.utc).isoformat())
        )

        clean_rows = len(clean_df)
        is_valid = clean_rows > 0 and invalid_ohlc_total == 0 and negative_cnt == 0

        report = ValidationReport(
            symbol=symbol,
            is_valid=is_valid,
            initial_rows=initial_rows,
            clean_rows=clean_rows,
            start_date=clean_df["Date"].iloc[0] if clean_rows > 0 else None,
            end_date=clean_df["Date"].iloc[-1] if clean_rows > 0 else None,
            missing_values=missing_dict,
            duplicate_dates_count=int(duplicate_dates_count),
            invalid_ohlc_count=invalid_ohlc_total,
            negative_values_count=negative_cnt,
            dropped_trailing_incomplete=dropped_trailing,
            issues=issues,
        )

        return clean_df, report
