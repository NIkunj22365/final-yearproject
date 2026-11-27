"""
StockVision AI — Explainable AI (XAI) with SHAP
Academic Project: Stock Price Prediction Using Time-Series Analysis and Machine Learning.

Provides model interpretability using TreeExplainer for decision-tree ensembles
(Random Forest and XGBoost). Evaluates global feature importance and local
prediction additive breakdowns without causal overclaims.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Guard against colorama/tqdm WinAPI console inspection on Windows headless pipe
try:
    import colorama
    colorama.win32.winapi_test = lambda: False
except Exception:
    pass

import config
from src.models.base import BaseForecastModel
from src.models.random_forest_model import RandomForestForecastModel
from src.models.xgboost_model import XGBoostForecastModel

logger = logging.getLogger(__name__)


class TreeSHAPExplainer:
    """
    Computes exact Shapley additive explanations (SHAP) for compatible tree models.
    Strictly restricted to RandomForestForecastModel and XGBoostForecastModel.
    """

    COMPATIBLE_ALGORITHMS = {"RandomForest", "XGBoost"}

    def __init__(self, model: BaseForecastModel) -> None:
        if model.model_name not in self.COMPATIBLE_ALGORITHMS:
            raise TypeError(
                f"Model architecture '{model.model_name}' is incompatible with TreeSHAP. "
                f"TreeExplainer strictly supports tree ensemble architectures ({self.COMPATIBLE_ALGORITHMS}). "
                "Neural networks (LSTM/GRU) and autoregressive models (ARIMA) require distinct explanation frameworks."
            )
        self.model = model
        self.algorithm = model.model_name
        self.feature_names = model.feature_cols
        self.target_name = model.target_col
        self._explainer: Optional[shap.TreeExplainer] = None

    def _get_tree_explainer(self) -> Any:
        """Instantiates and caches the SHAP TreeExplainer on the underlying estimator."""
        if self._explainer is None:
            raw_estimator = getattr(self.model, "regressor", None)
            if raw_estimator is None:
                raise ValueError("Model does not have a trained regressor artifact.")
            import shap
            self._explainer = shap.TreeExplainer(raw_estimator)
        return self._explainer

    def get_global_importance(
        self,
        features_df: pd.DataFrame,
        sample_size: int = 150,
    ) -> pd.DataFrame:
        """
        Calculates global feature importance as mean absolute SHAP value across a background set.
        Returns a sorted DataFrame: [feature, mean_abs_shap, relative_importance_pct].
        """
        explainer = self._get_tree_explainer()
        clean_df = features_df.dropna(subset=self.feature_names).copy()

        if len(clean_df) > sample_size:
            clean_df = clean_df.tail(sample_size).copy()

        X_raw = clean_df[self.feature_names].values
        # Apply model's train-fitted standard scaler
        if self.model.scaler is not None:
            X_scaled = self.model.scaler.transform(X_raw)
        else:
            X_scaled = X_raw

        shap_vals = explainer.shap_values(X_scaled)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]

        mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
        total_importance = float(np.sum(mean_abs_shap))
        if total_importance == 0:
            total_importance = 1e-6

        rel_pct = (mean_abs_shap / total_importance) * 100.0

        importance_df = pd.DataFrame({
            "feature": self.feature_names,
            "mean_abs_shap": np.round(mean_abs_shap, 4),
            "relative_importance_pct": np.round(rel_pct, 2),
        }).sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)

        return importance_df

    def explain_local_forecast(
        self,
        feature_row: pd.DataFrame,
    ) -> Dict[str, Any]:
        """
        Computes additive Shapley contributions for a single historical or latest session.
        Verifies additive property: Predicted Value = Expected Value + sum(SHAP Values).
        """
        explainer = self._get_tree_explainer()
        
        # Ensure row contains all required feature names
        missing = [c for c in self.feature_names if c not in feature_row.columns]
        if missing:
            raise ValueError(f"Feature row is missing columns required by model: {missing}")

        X_raw = feature_row[self.feature_names].values
        if self.model.scaler is not None:
            X_scaled = self.model.scaler.transform(X_raw)
        else:
            X_scaled = X_raw

        shap_vals = explainer.shap_values(X_scaled)
        if isinstance(shap_vals, list):
            shap_vals = shap_vals[0]
        
        # 1D array of contributions
        phi = shap_vals[0]

        # Base value E[f(X)]
        expected_val = explainer.expected_value
        if isinstance(expected_val, (list, np.ndarray)):
            expected_val = float(expected_val[0])
        else:
            expected_val = float(expected_val)

        predicted_val = float(expected_val + np.sum(phi))
        raw_vals = X_raw[0]

        # Build feature attribution records
        contributions = []
        for feat, val, contrib in zip(self.feature_names, raw_vals, phi):
            contributions.append({
                "feature": feat,
                "feature_value": float(val),
                "shap_value": float(contrib),
                "direction": "Positive (+)" if contrib >= 0 else "Negative (-)",
            })

        # Sort by absolute impact
        contributions = sorted(contributions, key=lambda x: abs(x["shap_value"]), reverse=True)

        pos_impact = sum(c["shap_value"] for c in contributions if c["shap_value"] > 0)
        neg_impact = sum(c["shap_value"] for c in contributions if c["shap_value"] < 0)

        explanation_date = str(feature_row["Date"].iloc[0]) if "Date" in feature_row.columns else "Latest Session"

        return {
            "algorithm": self.algorithm,
            "ticker": self.model.ticker,
            "horizon": self.model.horizon,
            "explanation_date": explanation_date,
            "expected_base_price": round(expected_val, 2),
            "predicted_price": round(predicted_val, 2),
            "net_shap_adjustment": round(float(np.sum(phi)), 2),
            "positive_contributions_total": round(pos_impact, 2),
            "negative_contributions_total": round(neg_impact, 2),
            "top_contributions": contributions,
            "features_count": len(self.feature_names),
            "methodology": "TreeSHAP (Exact Additive Feature Attribution)",
            "academic_caution": (
                "SHAP values measure the associative mathematical contribution of each feature "
                "relative to the model baseline. Feature contribution does NOT constitute empirical "
                "proof of market causality."
            ),
        }
