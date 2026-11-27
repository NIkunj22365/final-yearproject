"""
Tests for Phase G: Streamlit UI Utilities, Caching, and Page Integrity
"""

from __future__ import annotations

import py_compile
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

import config
from src.utils.ui_helpers import (
    compute_quote_summary,
    load_cached_inventory,
    load_cached_eval_results,
    load_cached_training_registry,
    load_cached_stock_data,
    load_cached_features,
)


def test_all_pages_and_app_syntax():
    """Verify that app.py and all 10 pages in pages/ compile cleanly without syntax errors."""
    app_file = config.PROJECT_ROOT / "app.py"
    assert app_file.exists(), "app.py missing"
    py_compile.compile(str(app_file), doraise=True)

    pages_dir = config.PROJECT_ROOT / "pages"
    page_files = sorted(list(pages_dir.glob("*.py")))
    assert len(page_files) == 10, f"Expected exactly 10 pages in pages/, found {len(page_files)}"

    for page_path in page_files:
        py_compile.compile(str(page_path), doraise=True)


def test_compute_quote_summary_for_available_asset():
    """Verify quote summary calculation on a verified ingested stock (RELIANCE.NS)."""
    summary = compute_quote_summary("RELIANCE.NS")
    assert summary["is_available"] is True
    assert summary["row_count"] > 2000
    assert summary["latest_price"] is not None and summary["latest_price"] > 0
    assert summary["prev_price"] is not None and summary["prev_price"] > 0
    assert summary["change_inr"] is not None
    assert summary["change_pct"] is not None
    assert summary["high_52w"] is not None and summary["high_52w"] >= summary["latest_price"] * 0.5
    assert summary["low_52w"] is not None and summary["low_52w"] <= summary["latest_price"] * 1.5


def test_compute_quote_summary_for_unavailable_asset():
    """Verify quote summary honestly marks missing assets as unavailable without synthetic numbers."""
    summary = compute_quote_summary("UNAVAILABLE_STOCK.NS")
    assert summary["is_available"] is False
    assert summary["row_count"] == 0
    assert summary["latest_price"] is None
    assert summary["change_inr"] is None

    nonexistent = compute_quote_summary("INVALID_TICKER_XYZ")
    assert nonexistent["is_available"] is False
    assert nonexistent["latest_price"] is None

    # Verify TATAMOTORS.NS is now available and has real market sessions
    tata_summary = compute_quote_summary("TATAMOTORS.NS")
    assert tata_summary["is_available"] is True
    assert tata_summary["row_count"] > 2000


def test_compute_quote_summary_for_benchmarks():
    """Verify quote summary for benchmark indices (^NSEI, ^BSESN)."""
    nifty = compute_quote_summary("^NSEI")
    assert nifty["is_available"] is True
    assert nifty["latest_price"] > 10000

    sensex = compute_quote_summary("^BSESN")
    assert sensex["is_available"] is True
    assert sensex["latest_price"] > 30000


def test_cached_loaders_return_expected_structures():
    """Verify cached data loaders retrieve expected data structures."""
    inventory = load_cached_inventory()
    assert isinstance(inventory, list)
    assert len(inventory) >= 8

    eval_data = load_cached_eval_results()
    assert isinstance(eval_data, dict)
    assert "RELIANCE.NS" in eval_data
    assert "1d" in eval_data["RELIANCE.NS"]

    registry = load_cached_training_registry()
    assert isinstance(registry, dict)
    assert "models" in registry


def test_ui_helpers_stock_and_feature_loaders():
    """Verify that cached stock and feature data loaders retrieve proper DataFrames."""
    stock_df = load_cached_stock_data("RELIANCE.NS")
    assert stock_df is not None and not stock_df.empty
    assert "Date" in stock_df.columns
    assert "Adj_Close" in stock_df.columns
    assert len(stock_df) > 2000

    feat_df = load_cached_features("RELIANCE.NS")
    assert feat_df is not None and not feat_df.empty
    assert "Date" in feat_df.columns
    assert "SMA_20" in feat_df.columns
    assert "RSI_14" in feat_df.columns
    assert "target_price_1d" in feat_df.columns
