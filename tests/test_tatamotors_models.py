"""
Tests for TATAMOTORS.NS Model Loading, Inference, and Academic Reporting Integrity.
"""

from __future__ import annotations

import json
from pathlib import Path
import pytest

import config
from src.utils.ui_helpers import (
    load_cached_model,
    load_cached_features,
    load_cached_eval_results,
    compute_quote_summary,
)
from src.utils.report_generator import ReportGenerator

TICKER = "TATAMOTORS.NS"
HORIZONS = [1, 5, 20]
MODEL_NAMES = ["ARIMA", "RandomForest", "XGBoost", "LSTM", "GRU"]


def test_tatamotors_quote_summary():
    """Verify TATAMOTORS.NS quote summary on real ingested market data."""
    summary = compute_quote_summary(TICKER)
    assert summary["is_available"] is True
    assert summary["row_count"] >= 2000
    assert summary["latest_price"] is not None and summary["latest_price"] > 0


@pytest.mark.parametrize("horizon", HORIZONS)
@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_tatamotors_model_loading_and_inference(model_name: str, horizon: int):
    """Verify that all 15 TATAMOTORS models load cleanly and produce a scalar prediction."""
    model, metadata, err = load_cached_model(model_name, TICKER, horizon)
    assert err is None, f"Error loading {model_name} for {TICKER} {horizon}d: {err}"
    assert model is not None, f"Model {model_name} for {TICKER} {horizon}d failed to load."

    feat_df = load_cached_features(TICKER)
    assert feat_df is not None and not feat_df.empty, f"Features dataframe empty for {TICKER}"

    # Provide sufficient lookback (>= 20) for recurrent models
    input_rows = feat_df.tail(25)
    predictions = model.predict(input_rows)
    assert len(predictions) > 0
    val = float(predictions[-1])
    assert val > 0, f"Predicted price should be positive, got {val}"


def test_tatamotors_evaluation_registry():
    """Verify that evaluation_results.json includes TATAMOTORS with all models and Naive baseline."""
    eval_results = load_cached_eval_results()
    assert TICKER in eval_results, f"{TICKER} missing from evaluation results"

    for h in [1, 5, 20]:
        h_key = f"{h}d"
        assert h_key in eval_results[TICKER], f"Horizon {h_key} missing for {TICKER}"
        h_data = eval_results[TICKER][h_key]
        assert "selected_best_model" in h_data
        assert h_data["selected_best_model"] in MODEL_NAMES

        models = h_data.get("models", {})
        for expected_m in MODEL_NAMES + ["NaivePersistence"]:
            assert expected_m in models, f"Model {expected_m} missing in evaluation results for {TICKER} {h_key}"


def test_tatamotors_pdf_generation():
    """Verify that ReportGenerator produces a valid academic research PDF for TATAMOTORS.NS."""
    pdf_bytes = ReportGenerator.generate_stock_pdf(ticker=TICKER, horizon=1)
    assert isinstance(pdf_bytes, bytes)
    assert len(pdf_bytes) > 2000, f"Expected non-empty PDF (>2000 bytes), got {len(pdf_bytes)}"
    assert pdf_bytes.startswith(b"%PDF"), "Generated output should have PDF magic header"
