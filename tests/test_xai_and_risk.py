"""
StockVision AI — Phase I Explainable AI, Uncertainty & Risk Unit Tests
Tests Tree SHAP compatibility & additivity, Conformal Prediction calibration & coverage,
and quantitative market risk analytics (VaR, Drawdown, Beta).
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

try:
    import colorama
    colorama.win32.winapi_test = lambda: False
except Exception:
    pass

import numpy as np
import pandas as pd
import pytest

import config
from src.data.pipeline import DataPipeline
from src.data.risk import RiskAnalyzer, RiskReport
from src.models.evaluation import TimeSeriesSplitter
from src.models.random_forest_model import RandomForestForecastModel
from src.models.xgboost_model import XGBoostForecastModel
from src.models.arima_model import ARIMAForecastModel
from src.models.uncertainty import ConformalIntervalPredictor, PredictionInterval
from src.models.xai import TreeSHAPExplainer


@pytest.fixture
def synthetic_risk_series() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Creates aligned synthetic asset and benchmark returns for risk testing."""
    np.random.seed(42)
    n_days = 250
    dates = pd.date_range("2023-01-01", periods=n_days, freq="B")

    # Generate benchmark returns
    bm_rets = np.random.normal(0.0005, 0.012, n_days)
    bm_prices = 18000.0 * np.exp(np.cumsum(bm_rets))

    # Generate asset returns with beta ~ 1.2
    noise = np.random.normal(0.0, 0.008, n_days)
    asset_rets = 1.2 * bm_rets + noise
    asset_prices = 2500.0 * np.exp(np.cumsum(asset_rets))

    asset_df = pd.DataFrame({
        "Date": dates,
        "Adj_Close": asset_prices,
        "Close": asset_prices,
        "symbol": "SYNTH_ASSET",
    })

    bm_df = pd.DataFrame({
        "Date": dates,
        "Adj_Close": bm_prices,
        "Close": bm_prices,
        "symbol": "^NSEI",
    })

    return asset_df, bm_df


def test_tree_shap_compatibility_and_rejection():
    """Verify Tree SHAP accepts tree models and rejects neural/autoregressive models."""
    rf_model = RandomForestForecastModel("SYNTH.NS", 1)
    explainer_rf = TreeSHAPExplainer(rf_model)
    assert explainer_rf.algorithm == "RandomForest"

    xgb_model = XGBoostForecastModel("SYNTH.NS", 1)
    explainer_xgb = TreeSHAPExplainer(xgb_model)
    assert explainer_xgb.algorithm == "XGBoost"

    arima_model = ARIMAForecastModel("SYNTH.NS", 1)
    with pytest.raises(TypeError, match="incompatible with TreeSHAP"):
        TreeSHAPExplainer(arima_model)


def test_tree_shap_global_and_local_explanations(tmp_path):
    """Verify Tree SHAP global importance calculation and local additive balance."""
    # Create synthetic dataset with features
    np.random.seed(42)
    n = 100
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    f1 = np.random.randn(n)
    f2 = np.random.randn(n)
    target = 100.0 + 5.0 * f1 - 3.0 * f2 + np.random.randn(n) * 0.5

    df = pd.DataFrame({
        "Date": dates,
        "feature_1": f1,
        "feature_2": f2,
        "target_price_1d": target,
    })
    feature_cols = ["feature_1", "feature_2"]

    model = RandomForestForecastModel("SYNTH.NS", 1, n_estimators=20)
    model.fit(df, feature_cols=feature_cols, target_col="target_price_1d")

    explainer = TreeSHAPExplainer(model)
    importance_df = explainer.get_global_importance(df, sample_size=50)

    assert len(importance_df) == 2
    assert "feature" in importance_df.columns
    assert "mean_abs_shap" in importance_df.columns
    assert (importance_df["mean_abs_shap"] >= 0).all()

    # Local explanation
    local_exp = explainer.explain_local_forecast(df.iloc[-1:])
    expected_base = local_exp["expected_base_price"]
    net_shap = local_exp["net_shap_adjustment"]
    pred_price = local_exp["predicted_price"]

    # Verify additive property: pred_price = expected_base + net_shap
    assert pytest.approx(pred_price, abs=0.1) == expected_base + net_shap


def test_conformal_prediction_intervals():
    """Verify conformal prediction calibration, quantile calculation, and empirical coverage."""
    np.random.seed(42)
    n = 120
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    f1 = np.linspace(10, 50, n)
    target = 100.0 + f1 + np.random.randn(n) * 2.0

    df = pd.DataFrame({
        "Date": dates,
        "feature_1": f1,
        "target_price_1d": target,
    })

    train_df = df.iloc[:70].copy()
    val_df = df.iloc[70:95].copy()
    test_df = df.iloc[95:].copy()

    model = RandomForestForecastModel("SYNTH.NS", 1, n_estimators=20)
    model.fit(train_df, feature_cols=["feature_1"], target_col="target_price_1d")

    predictor = ConformalIntervalPredictor(
        model=model,
        validation_df=val_df,
        target_col="target_price_1d",
    )

    q = predictor.compute_conformal_quantile(nominal_coverage=0.90)
    assert q > 0.0

    interval = predictor.predict_interval(
        feature_row=test_df.iloc[-1:],
        nominal_coverage=0.90,
        test_df=test_df,
    )

    assert isinstance(interval, PredictionInterval)
    assert interval.lower_bound <= interval.point_forecast <= interval.upper_bound
    assert interval.interval_width > 0.0
    assert interval.nominal_coverage == 0.90
    assert interval.empirical_test_coverage is not None
    assert 0.0 <= interval.empirical_test_coverage <= 100.0


def test_quantitative_risk_calculations(synthetic_risk_series):
    """Verify market risk analytics: volatility, VaR, drawdown, and Beta."""
    asset_df, bm_df = synthetic_risk_series

    report = RiskAnalyzer.calculate_risk_profile(
        asset_df=asset_df,
        benchmark_df=bm_df,
        lookback_days=250,
        window_name="1 Year Synthetic",
        benchmark_symbol="^NSEI",
    )

    assert isinstance(report, RiskReport)
    assert report.sample_count >= 200
    assert report.annualized_volatility_pct > 0.0
    assert report.historical_var_95_pct > 0.0
    assert report.historical_var_99_pct >= report.historical_var_95_pct
    assert report.cvar_95_pct >= report.historical_var_95_pct
    assert report.maximum_drawdown_pct <= 0.0
    assert report.beta_nifty is not None
    # Synthetic generator set beta ~ 1.2
    assert 0.8 <= report.beta_nifty <= 1.6
    assert -1.0 <= report.correlation_nifty <= 1.0


def test_risk_analyzer_rejects_insufficient_data():
    """Verify that RiskAnalyzer rejects datasets with fewer than 30 observations."""
    short_df = pd.DataFrame({
        "Date": pd.date_range("2023-01-01", periods=15),
        "Adj_Close": np.linspace(100, 110, 15),
    })

    with pytest.raises(ValueError, match="Insufficient data"):
        RiskAnalyzer.calculate_risk_profile(asset_df=short_df)
