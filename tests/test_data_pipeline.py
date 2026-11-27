"""
StockVision AI — Phase B Data Pipeline & Validator Unit Tests
Validates schema enforcement, duplicate dates, boundary constraints, and error handling.
NOTE: Synthetic fixtures are isolated strictly within this test file.
"""

from __future__ import annotations

import pandas as pd
import pytest
from src.data.base_provider import BaseMarketDataProvider, DownloadStatus
from src.data.pipeline import DataPipeline, sanitize_filename
from src.data.validator import DataValidator
from src.data.yfinance_provider import YFinanceProvider
import config


# --- Isolated Synthetic Test Fixtures ---
@pytest.fixture
def valid_synthetic_df() -> pd.DataFrame:
    """Creates a strictly isolated, valid OHLCV synthetic test DataFrame."""
    dates = pd.date_range("2024-01-01", periods=10, freq="D")
    data = {
        "Date": dates,
        "Open": [100.0 + i for i in range(10)],
        "High": [105.0 + i for i in range(10)],
        "Low": [95.0 + i for i in range(10)],
        "Close": [102.0 + i for i in range(10)],
        "Adj Close": [101.5 + i for i in range(10)],
        "Volume": [1000 + i * 10 for i in range(10)],
        "Dividends": [0.0] * 10,
        "Stock Splits": [0.0] * 10,
    }
    return pd.DataFrame(data)


@pytest.fixture
def validator() -> DataValidator:
    return DataValidator()


# --- Validation Tests ---
def test_valid_data_validation(validator: DataValidator, valid_synthetic_df: pd.DataFrame):
    """Test that standard compliant data passes validation."""
    clean_df, report = validator.validate_and_clean(valid_synthetic_df, symbol="TEST.NS")
    assert report.is_valid is True
    assert report.clean_rows == 10
    assert report.invalid_ohlc_count == 0
    assert report.negative_values_count == 0
    assert report.start_date == "2024-01-01"
    assert report.end_date == "2024-01-10"
    assert "Adj_Close" in clean_df.columns


def test_schema_missing_column(validator: DataValidator):
    """Test that missing required columns triggers a validation failure."""
    incomplete_df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=5),
        "Open": [100.0] * 5,
        "Close": [102.0] * 5,
        # Missing High, Low, Adj Close, Volume
    })
    clean_df, report = validator.validate_and_clean(incomplete_df, symbol="TEST.NS")
    assert report.is_valid is False
    assert clean_df.empty
    assert any("Schema violation" in issue for issue in report.issues)


def test_duplicate_dates_handling(validator: DataValidator):
    """Test that duplicate timestamps are detected and deduplicated."""
    dates = [
        "2024-01-01",
        "2024-01-02",
        "2024-01-02",  # Duplicate
        "2024-01-03",
    ]
    df = pd.DataFrame({
        "Date": pd.to_datetime(dates),
        "Open": [100.0, 101.0, 101.5, 102.0],
        "High": [105.0, 106.0, 106.5, 107.0],
        "Low": [95.0, 96.0, 96.5, 97.0],
        "Close": [102.0, 103.0, 103.5, 104.0],
        "Adj Close": [102.0, 103.0, 103.5, 104.0],
        "Volume": [1000, 1100, 1150, 1200],
    })
    clean_df, report = validator.validate_and_clean(df, symbol="TEST.NS")
    assert report.duplicate_dates_count == 1
    assert report.clean_rows == 3
    assert len(clean_df) == 3


def test_invalid_ohlc_relationships(validator: DataValidator):
    """Test that invalid OHLC logic (e.g. High < Low or Low > Close) is flagged."""
    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=3),
        "Open": [100.0, 100.0, 100.0],
        "High": [90.0, 110.0, 110.0],  # Invalid: High (90) < Open (100) and Low (95)
        "Low": [95.0, 95.0, 95.0],
        "Close": [98.0, 98.0, 98.0],
        "Adj Close": [98.0, 98.0, 98.0],
        "Volume": [1000, 1000, 1000],
    })
    clean_df, report = validator.validate_and_clean(df, symbol="TEST.NS")
    assert report.is_valid is False
    assert report.invalid_ohlc_count > 0
    assert any("invalid OHLC relationship" in issue for issue in report.issues)


def test_negative_price_detection(validator: DataValidator):
    """Test that negative prices or volumes trigger validation failure."""
    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=2),
        "Open": [100.0, -50.0],  # Impossible negative price
        "High": [105.0, 60.0],
        "Low": [95.0, -60.0],
        "Close": [102.0, 55.0],
        "Adj Close": [102.0, 55.0],
        "Volume": [1000, 1000],
    })
    clean_df, report = validator.validate_and_clean(df, symbol="TEST.NS")
    assert report.is_valid is False
    assert report.negative_values_count > 0


def test_trailing_incomplete_row_removal(validator: DataValidator):
    """Test that trailing intraday rows with NaN values are safely dropped."""
    df = pd.DataFrame({
        "Date": pd.date_range("2024-01-01", periods=4),
        "Open": [100.0, 101.0, 102.0, float("nan")],
        "High": [105.0, 106.0, 107.0, float("nan")],
        "Low": [95.0, 96.0, 97.0, float("nan")],
        "Close": [102.0, 103.0, 104.0, float("nan")],
        "Adj Close": [102.0, 103.0, 104.0, float("nan")],
        "Volume": [1000, 1000, 1000, 0],
    })
    clean_df, report = validator.validate_and_clean(df, symbol="TEST.NS")
    assert report.dropped_trailing_incomplete == 1
    assert report.clean_rows == 3
    assert len(clean_df) == 3


# --- Pipeline & Provider Tests ---
class MockFailingProvider(BaseMarketDataProvider):
    """Mock provider simulating an unsupported or network-blocked symbol."""
    @property
    def provider_name(self) -> str:
        return "MockFailingProvider"

    @property
    def is_official_api(self) -> bool:
        return False

    def fetch_historical(self, symbol: str, period: str = "10y", start=None, end=None):
        raise ConnectionError("Network unreachable")

    def verify_availability(self, symbol: str) -> bool:
        return False


def test_pipeline_provider_failure_handling(tmp_path):
    """Test that provider exceptions are handled gracefully without application crash."""
    failing_provider = MockFailingProvider()
    pipeline = DataPipeline(provider=failing_provider)
    result = pipeline.fetch_and_process_symbol("FAIL.NS")
    assert result.status == DownloadStatus.FAILED
    assert "Network unreachable" in result.error_message


def test_filename_sanitizer():
    """Verify benchmark symbols with special characters are safely escaped for disk."""
    assert sanitize_filename("^NSEI") == "INDEX_NSEI"
    assert sanitize_filename("RELIANCE.NS") == "RELIANCE_NS"


def test_real_dataset_integrity():
    """Verify that collected real datasets exist and meet required schemas."""
    inventory = DataPipeline.load_inventory()
    assert len(inventory) > 0, "Inventory must contain records from Phase B collection"
    
    # Check at least one successful equity
    reliance = next((item for item in inventory if item["symbol"] == "RELIANCE.NS"), None)
    assert reliance is not None
    assert reliance["status"] == "SUCCESS"
    assert reliance["row_count"] > 1000
    
    # Load through pipeline
    rel_df = DataPipeline.load_processed_data("RELIANCE.NS")
    assert rel_df is not None
    assert not rel_df.empty
    assert "Adj_Close" in rel_df.columns
    assert "Close" in rel_df.columns
    assert "Date" in rel_df.columns
