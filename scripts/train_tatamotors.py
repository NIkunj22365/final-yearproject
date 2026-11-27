"""
StockVision AI — Local TATAMOTORS.NS Model Trainer
===================================================
Phase 6: Trains all 15 missing TATAMOTORS.NS models locally.

Run from the project root:
    python scripts/train_tatamotors.py

Academic Project: Stock Price Prediction Using Time-Series Analysis and ML.
DISCLAIMER: Educational purposes only. Not investment advice.
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("local_trainer")

TICKER   = "TATAMOTORS.NS"
HORIZONS = [1, 5, 20]


def run_training() -> None:
    from src.models.trainer import BaselineModelTrainer

    feat_path = config.PROCESSED_DATA_DIR / "TATAMOTORS_NS_features.csv"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"Feature CSV not found: {feat_path}\n"
            "Run the data pipeline first (pages/2_Data_Explorer.py or yfinance_provider.py)."
        )

    import pandas as pd
    feature_df = pd.read_csv(feat_path)
    logger.info(f"Loaded features: {feature_df.shape[0]} rows × {feature_df.shape[1]} cols")

    # ── Baseline models (ARIMA, RF, XGBoost) ──────────────────────────────────
    logger.info("=== Training Baseline Models (ARIMA / RF / XGBoost) ===")
    baseline_trainer = BaselineModelTrainer(
        models_dir=config.MODELS_DIR,
        scalers_dir=config.SCALERS_DIR,
    )
    baseline_results: dict = {}
    for h in HORIZONS:
        t0 = time.time()
        res = baseline_trainer.train_ticker_horizon(
            ticker=TICKER, horizon=h, feature_df=feature_df
        )
        elapsed = time.time() - t0
        baseline_results[f"{h}d"] = res
        for model_name, info in res.items():
            status = info.get("status", "UNKNOWN")
            icon = "✅" if status == "SUCCESS" else "❌"
            logger.info(f"  {icon} {model_name} {h}d — {status}  ({elapsed:.1f}s)")

    # ── Recurrent models (LSTM, GRU) ──────────────────────────────────────────
    logger.info("=== Training Recurrent Models (LSTM / GRU) ===")
    recurrent_results: dict = {}
    for h in HORIZONS:
        t0 = time.time()
        res = baseline_trainer.train_recurrent_ticker_horizon(
            ticker=TICKER, horizon=h, feature_df=feature_df
        )
        elapsed = time.time() - t0
        recurrent_results[f"{h}d"] = res
        for model_name, info in res.items():
            status = info.get("status", "UNKNOWN")
            icon = "✅" if status == "SUCCESS" else "❌"
            logger.info(f"  {icon} {model_name} {h}d — {status}  ({elapsed:.1f}s)")

    # ── Merge and save registry ────────────────────────────────────────────────
    merged: dict = {}
    for h_key in [f"{h}d" for h in HORIZONS]:
        merged[h_key] = {}
        merged[h_key].update(baseline_results.get(h_key, {}))
        merged[h_key].update(recurrent_results.get(h_key, {}))

    registry_path = config.MODELS_DIR / "training_registry.json"
    registry: dict = {"updated_at": "", "models": {}}
    if registry_path.exists():
        with open(registry_path, encoding="utf-8") as f:
            registry = json.load(f)

    registry["models"][TICKER] = merged
    registry["updated_at"] = datetime.now(timezone.utc).isoformat()

    with open(registry_path, "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)
    logger.info(f"Registry updated → {registry_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    total_success = sum(
        1 for h_data in merged.values()
        for info in h_data.values()
        if info.get("status") == "SUCCESS"
    )
    total_failed = sum(
        1 for h_data in merged.values()
        for info in h_data.values()
        if info.get("status") != "SUCCESS"
    )
    logger.info(f"\n{'='*60}")
    logger.info(f"  DONE — ✅ {total_success}/15 succeeded  ❌ {total_failed}/15 failed")
    logger.info(f"{'='*60}")

    if total_failed > 0:
        logger.warning("Some models failed. Check logs above for details.")
        sys.exit(1)


if __name__ == "__main__":
    run_training()
