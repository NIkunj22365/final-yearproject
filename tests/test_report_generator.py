"""
StockVision AI — Phase K Report Generator & Export Unit Tests
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.
"""

from __future__ import annotations

import io
import pytest

from src.utils.report_generator import ReportGenerator


def test_pdf_dossier_generation_returns_valid_pdf_bytes():
    """Verify that ReportGenerator builds a valid PDF document with %PDF magic header."""
    pdf_bytes = ReportGenerator.generate_stock_pdf(ticker="RELIANCE.NS", horizon=1)
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 1000
    # PDF magic header verification
    assert pdf_bytes.startswith(b"%PDF")


def test_inventory_csv_export_format():
    """Verify inventory CSV export produces tabular data with required columns."""
    csv_str = ReportGenerator.export_inventory_csv()
    assert isinstance(csv_str, str)
    assert len(csv_str) > 0
    assert "symbol" in csv_str
    assert "row_count" in csv_str


def test_model_benchmark_csv_export_format():
    """Verify model benchmark CSV export contains evaluation columns."""
    csv_str = ReportGenerator.export_model_benchmark_csv()
    assert isinstance(csv_str, str)
    assert len(csv_str) > 0
    assert "ticker" in csv_str
    assert "horizon" in csv_str
    assert "model" in csv_str
    assert "val_mae" in csv_str
    assert "test_mae" in csv_str
