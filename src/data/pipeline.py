"""
StockVision AI — Historical Market Data Pipeline & Persistence
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Orchestrates downloading, schema validation, caching, local file persistence,
and audit reporting for configured equities and benchmarks.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd

import config
from src.data.base_provider import BaseMarketDataProvider, DownloadResult, DownloadStatus
from src.data.validator import DataValidator, ValidationReport
from src.data.yfinance_provider import YFinanceProvider

logger = logging.getLogger(__name__)


def sanitize_filename(symbol: str) -> str:
    """Sanitize symbols like ^NSEI or RELIANCE.NS for Windows filesystem paths."""
    return symbol.replace("^", "INDEX_").replace(".", "_")


class DataPipeline:
    """
    Manages data ingestion, validation, disk caching, and dataset card creation.
    """

    def __init__(
        self,
        provider: Optional[BaseMarketDataProvider] = None,
        validator: Optional[DataValidator] = None,
        cache_hours: int = 24,
    ) -> None:
        self.provider = provider or YFinanceProvider()
        self.validator = validator or DataValidator()
        self.cache_hours = cache_hours

    def _is_cache_fresh(self, file_path: Path) -> bool:
        """Check if a file exists and was modified within cache_hours."""
        if not file_path.exists():
            return False
        mtime = datetime.fromtimestamp(file_path.stat().st_mtime, tz=timezone.utc)
        age = datetime.now(timezone.utc) - mtime
        return age.total_seconds() < (self.cache_hours * 3600)

    def fetch_and_process_symbol(
        self,
        symbol: str,
        period: str = "10y",
        force_refresh: bool = False,
    ) -> DownloadResult:
        """
        Fetch, validate, and persist one symbol.
        """
        clean_name = sanitize_filename(symbol)
        raw_file = config.RAW_DATA_DIR / f"{clean_name}_raw.csv"
        processed_file = config.PROCESSED_DATA_DIR / f"{clean_name}_processed.csv"

        # Check existing cache
        if not force_refresh and self._is_cache_fresh(processed_file):
            logger.info(f"Using cached processed data for {symbol}: {processed_file}")
            try:
                cached_df = pd.read_csv(processed_file)
                if not cached_df.empty and "Date" in cached_df.columns:
                    return DownloadResult(
                        symbol=symbol,
                        status=DownloadStatus.SUCCESS,
                        provider=cached_df["Provider"].iloc[0] if "Provider" in cached_df.columns else self.provider.provider_name,
                        retrieval_timestamp=cached_df["Retrieval_Timestamp"].iloc[0] if "Retrieval_Timestamp" in cached_df.columns else "cached",
                        row_count=len(cached_df),
                        start_date=str(cached_df["Date"].iloc[0]),
                        end_date=str(cached_df["Date"].iloc[-1]),
                        raw_path=str(raw_file) if raw_file.exists() else None,
                        processed_path=str(processed_file),
                        validation_issues=["Loaded from fresh local cache."],
                    )
            except Exception as e:
                logger.warning(f"Failed reading cache for {symbol}, re-downloading: {e}")

        # Perform actual download
        retrieval_time = datetime.now(timezone.utc).isoformat()
        try:
            raw_df = self.provider.fetch_historical(symbol, period=period)
        except Exception as exc:
            logger.error(f"Provider failed for {symbol}: {exc}")
            return DownloadResult(
                symbol=symbol,
                status=DownloadStatus.FAILED,
                provider=self.provider.provider_name,
                retrieval_timestamp=retrieval_time,
                error_message=f"Network or provider error: {str(exc)}",
            )

        if raw_df is None or raw_df.empty:
            logger.warning(f"No records available from provider for {symbol}")
            return DownloadResult(
                symbol=symbol,
                status=DownloadStatus.UNAVAILABLE,
                provider=self.provider.provider_name,
                retrieval_timestamp=retrieval_time,
                error_message="Provider returned 0 records. Symbol may be delisted, suspended, or unquoted.",
            )

        # Save Raw Data
        try:
            raw_df.to_csv(raw_file)
        except Exception as e:
            logger.warning(f"Could not persist raw file for {symbol}: {e}")

        # Validate & Clean
        clean_df, report = self.validator.validate_and_clean(
            df=raw_df,
            symbol=symbol,
            provider=self.provider.provider_name,
            retrieval_timestamp=retrieval_time,
        )

        if clean_df.empty or not report.is_valid:
            status = DownloadStatus.PARTIAL if not clean_df.empty else DownloadStatus.FAILED
            return DownloadResult(
                symbol=symbol,
                status=status,
                provider=self.provider.provider_name,
                retrieval_timestamp=retrieval_time,
                row_count=len(clean_df),
                raw_path=str(raw_file),
                error_message="Validation checks failed. Review issues list.",
                validation_issues=report.issues,
            )

        # Save Processed Data
        clean_df.to_csv(processed_file, index=False)

        return DownloadResult(
            symbol=symbol,
            status=DownloadStatus.SUCCESS,
            provider=self.provider.provider_name,
            retrieval_timestamp=retrieval_time,
            row_count=len(clean_df),
            start_date=report.start_date,
            end_date=report.end_date,
            raw_path=str(raw_file),
            processed_path=str(processed_file),
            validation_issues=report.issues,
        )

    def download_universe(
        self,
        symbols: Optional[List[str]] = None,
        period: str = "10y",
        force_refresh: bool = False,
    ) -> Dict[str, DownloadResult]:
        """
        Download and validate all target symbols and persist reports.
        """
        if symbols is None:
            symbols = list(config.DEFAULT_EQUITIES.keys()) + list(config.DEFAULT_BENCHMARKS.keys())

        results: Dict[str, DownloadResult] = {}
        for sym in symbols:
            res = self.fetch_and_process_symbol(sym, period=period, force_refresh=force_refresh)
            results[sym] = res

        # Generate & Persist Metadata
        self.save_metadata_reports(results)
        return results

    def save_metadata_reports(self, results: Dict[str, DownloadResult]) -> None:
        """Persist inventory, quality report, and data dictionary to data/metadata/."""
        inventory = []
        quality_report = []

        for sym, res in results.items():
            raw_p = None
            if res.raw_path:
                try:
                    p = Path(res.raw_path)
                    raw_p = p.relative_to(config.PROJECT_ROOT).as_posix() if p.is_absolute() and config.PROJECT_ROOT in p.parents else f"data/raw/{p.name}"
                except Exception:
                    raw_p = str(res.raw_path)

            proc_p = None
            if res.processed_path:
                try:
                    p = Path(res.processed_path)
                    proc_p = p.relative_to(config.PROJECT_ROOT).as_posix() if p.is_absolute() and config.PROJECT_ROOT in p.parents else f"data/processed/{p.name}"
                except Exception:
                    proc_p = str(res.processed_path)

            item = {
                "symbol": sym,
                "status": res.status.value,
                "provider": res.provider,
                "retrieval_timestamp": res.retrieval_timestamp,
                "row_count": res.row_count,
                "start_date": res.start_date,
                "end_date": res.end_date,
                "raw_path": raw_p,
                "processed_path": proc_p,
                "error_message": res.error_message,
                "validation_issues": res.validation_issues,
            }
            inventory.append(item)
            quality_report.append(item)

        inventory_file = config.METADATA_DIR / "dataset_inventory.json"
        quality_file = config.METADATA_DIR / "data_quality_report.json"
        dictionary_file = config.METADATA_DIR / "data_dictionary.md"

        with open(inventory_file, "w", encoding="utf-8") as f:
            json.dump(inventory, f, indent=2)

        with open(quality_file, "w", encoding="utf-8") as f:
            json.dump(quality_report, f, indent=2)

        # Write Data Dictionary Markdown Document
        dict_md = self._generate_data_dictionary_md(results)
        with open(dictionary_file, "w", encoding="utf-8") as f:
            f.write(dict_md)

    def _generate_data_dictionary_md(self, results: Dict[str, DownloadResult]) -> str:
        """Create documentation dataset card in markdown format."""
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        lines = [
            "# StockVision AI — Dataset Card & Data Dictionary",
            "",
            f"**Last Ingestion Run:** {now_str}",
            f"**Primary Provider:** {self.provider.provider_name}",
            "**Exchange Focus:** National Stock Exchange of India (NSE)",
            "",
            "## Provider Disclaimer & Terms Notice",
            "> `yfinance` is an open-source, unofficial Yahoo Finance scraping library. "
            "It is NOT an official NSE API. The data is provided for academic, educational, and research "
            "purposes only. Review Yahoo Finance terms of service before any redistribution.",
            "",
            "## Column Specification (`data/processed/`)",
            "| Column Name | Data Type | Description | Basis / Notes |",
            "|---|---|---|---|",
            "| `Date` | String (YYYY-MM-DD) | Calendar trading session date | Chronologically sorted ascending |",
            "| `Open` | Float64 | Opening price of the session | Raw currency units (INR) |",
            "| `High` | Float64 | Highest traded price during session | Raw currency units (INR) |",
            "| `Low` | Float64 | Lowest traded price during session | Raw currency units (INR) |",
            "| `Close` | Float64 | Official closing price | Unadjusted for corporate actions |",
            "| `Adj_Close` | Float64 | Adjusted closing price | Continuous series adjusted for dividends & splits |",
            "| `Volume` | Int64 / Float64 | Number of shares traded | Traded volume |",
            "| `Dividends` | Float64 | Dividend payout amount per share | Recorded on ex-dividend date |",
            "| `Stock_Splits` | Float64 | Stock split ratio | Recorded on split execution date |",
            "| `Symbol` | String | Ticker symbol on exchange | E.g. `RELIANCE.NS` |",
            "| `Provider` | String | Source data adapter identifier | E.g. `yfinance` |",
            "| `Retrieval_Timestamp` | String (ISO-8601) | Exact timestamp of download | UTC provenance tracking |",
            "",
            "## Actual Ingested Coverage Summary",
            "| Symbol | Status | First Date | Last Date | Row Count | Missing / Issues |",
            "|---|---|---|---|---|---|",
        ]

        for sym, r in results.items():
            issues_str = "; ".join(r.validation_issues) if r.validation_issues else "None (Clean)"
            if r.error_message:
                issues_str = f"Error: {r.error_message}"
            lines.append(
                f"| `{sym}` | **{r.status.value}** | {r.start_date or '—'} | {r.end_date or '—'} | {r.row_count} | {issues_str} |"
            )

        lines.extend([
            "",
            "## Transformations & Integrity Rules Applied",
            "1. **No Lookahead Leakage:** Feature scalers and statistical indicators are fitted strictly on historical training dates in downstream phases.",
            "2. **No Synthetic Date Filling:** Non-trading days (weekends, market holidays) are NOT filled with interpolated prices. Only actual traded exchange sessions are preserved.",
            "3. **Dual Price Basis:** Both unadjusted `Close` and split/dividend-adjusted `Adj_Close` are preserved. Downstream modeling targets strictly use continuous `Adj_Close` to prevent artificial split price drop artifacts.",
            "4. **Boundary Validation:** Enforced $High \\ge Low$, $High \\ge Open$, $High \\ge Close$, $Low \\le Open$, $Low \\le Close$, and Non-negativity.",
            "5. **Incomplete Row Pruning:** Any trailing incomplete intraday row containing NaNs is removed and noted in the quality report.",
        ])

        return "\n".join(lines)

    @staticmethod
    def load_processed_data(symbol: str) -> Optional[pd.DataFrame]:
        """Load processed CSV for a symbol if it exists."""
        clean_name = sanitize_filename(symbol)
        file_path = config.PROCESSED_DATA_DIR / f"{clean_name}_processed.csv"
        if file_path.exists():
            return pd.read_csv(file_path)
        return None

    @staticmethod
    def load_inventory() -> List[Dict]:
        """Load dataset inventory list from metadata."""
        file_path = config.METADATA_DIR / "dataset_inventory.json"
        if file_path.exists():
            with open(file_path, "r", encoding="utf-8") as f:
                return json.load(f)
        return []
