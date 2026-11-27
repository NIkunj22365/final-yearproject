"""
StockVision AI — TATAMOTORS.NS Model Training Script (Step 2 of 3)
===================================================================
Run AFTER 01_colab_setup.py.

Trains all 15 missing TATAMOTORS.NS models:
  - ARIMA      × 3 horizons (1d, 5d, 20d)
  - RandomForest × 3 horizons
  - XGBoost    × 3 horizons
  - LSTM       × 3 horizons
  - GRU        × 3 horizons

Academic Project: Stock Price Prediction Using Time-Series Analysis and ML.
DISCLAIMER: Educational purposes only. Not investment advice.

Expected runtime (Colab T4 GPU): ~15–25 minutes.
Expected runtime (Colab CPU):    ~35–55 minutes.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("colab_trainer")

# ── Paths ─────────────────────────────────────────────────────────────────────
WORK_DIR = "/content/stockvision"
os.chdir(WORK_DIR)
if WORK_DIR not in sys.path:
    sys.path.insert(0, WORK_DIR)

MODELS_DIR  = Path(WORK_DIR) / "artifacts" / "models"
SCALERS_DIR = Path(WORK_DIR) / "artifacts" / "scalers"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
SCALERS_DIR.mkdir(parents=True, exist_ok=True)

FEAT_CSV = Path(WORK_DIR) / "data" / "processed" / "TATAMOTORS_NS_features.csv"
TICKER   = "TATAMOTORS.NS"
HORIZONS = [1, 5, 20]

# Feature columns (must match trainer.py DEFAULT_FEATURE_COLUMNS)
FEATURE_COLUMNS = [
    "return_1d", "return_2d", "return_5d", "return_10d", "return_20d",
    "return_lag_1", "return_lag_2", "return_lag_5", "return_lag_10", "return_lag_20",
    "rolling_std_5", "rolling_std_20",
    "SMA_20", "SMA_50", "SMA_200",
    "EMA_12", "EMA_20", "EMA_26", "EMA_50",
    "RSI_14",
    "MACD_line", "MACD_signal", "MACD_hist",
    "BB_upper_20", "BB_middle_20", "BB_lower_20", "BB_bandwidth_20",
    "ATR_14",
    "volume_change", "volume_SMA_20", "volume_std_20",
    "benchmark_nifty_return", "benchmark_sensex_return", "benchmark_vix_change",
]

# ── Load feature data ─────────────────────────────────────────────────────────
print(f"\n📂 Loading feature data from {FEAT_CSV} ...")
feature_df = pd.read_csv(FEAT_CSV)
print(f"   Shape: {feature_df.shape[0]} rows × {feature_df.shape[1]} columns")

avail_features = [c for c in FEATURE_COLUMNS if c in feature_df.columns]
print(f"   Available feature columns: {len(avail_features)} / {len(FEATURE_COLUMNS)}")

# ── Import model classes ──────────────────────────────────────────────────────
from src.models.arima_model import ARIMAForecastModel
from src.models.random_forest_model import RandomForestForecastModel
from src.models.xgboost_model import XGBoostForecastModel
from src.models.recurrent_models import LSTMForecastModel, GRUForecastModel

# ── Training results registry ─────────────────────────────────────────────────
registry: dict = {TICKER: {}}
start_total = time.time()

# ── Train per horizon ─────────────────────────────────────────────────────────
for horizon in HORIZONS:
    target_col = f"target_price_{horizon}d"
    h_key      = f"{horizon}d"
    registry[TICKER][h_key] = {}

    print(f"\n{'='*60}")
    print(f"  HORIZON: {horizon} trading day(s)   target_col={target_col}")
    print(f"{'='*60}")

    # Chronological split — same as local trainer.py
    df = feature_df.sort_values("Date", ascending=True).reset_index(drop=True)
    valid_df = df.dropna(subset=[target_col]).copy()
    if len(valid_df) < 250:
        logger.warning(f"Only {len(valid_df)} rows — skipping horizon {horizon}d.")
        continue

    n         = len(valid_df)
    train_end = int(n * 0.70)
    val_end   = int(n * 0.85)
    train_df  = valid_df.iloc[:train_end].copy()
    val_df    = valid_df.iloc[train_end:val_end].copy()
    print(f"   Split — train: {len(train_df)}, val: {len(val_df)}, test: {n - val_end}")

    # 1. ARIMA ----------------------------------------------------------------
    t0 = time.time()
    try:
        arima = ARIMAForecastModel(ticker=TICKER, horizon=horizon)
        arima.fit(train_df=train_df, target_col=target_col, auto_select_order=True)
        art_path = arima.save(MODELS_DIR)
        registry[TICKER][h_key]["ARIMA"] = {
            "status": "SUCCESS",
            "artifact": str(art_path),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"   ✅ ARIMA      saved → {art_path.name}  ({time.time()-t0:.1f}s)")
    except Exception as e:
        registry[TICKER][h_key]["ARIMA"] = {"status": "FAILED", "error": str(e)}
        print(f"   ❌ ARIMA      FAILED: {e}")

    # 2. Random Forest --------------------------------------------------------
    t0 = time.time()
    try:
        rf = RandomForestForecastModel(ticker=TICKER, horizon=horizon)
        rf.fit(train_df=train_df, feature_cols=avail_features, target_col=target_col)
        art_path = rf.save(MODELS_DIR)
        registry[TICKER][h_key]["RandomForest"] = {
            "status": "SUCCESS",
            "artifact": str(art_path),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"   ✅ RandomForest saved → {art_path.name}  ({time.time()-t0:.1f}s)")
    except Exception as e:
        registry[TICKER][h_key]["RandomForest"] = {"status": "FAILED", "error": str(e)}
        print(f"   ❌ RandomForest FAILED: {e}")

    # 3. XGBoost --------------------------------------------------------------
    t0 = time.time()
    try:
        xgb = XGBoostForecastModel(ticker=TICKER, horizon=horizon)
        xgb.fit(train_df=train_df, feature_cols=avail_features, target_col=target_col)
        art_path = xgb.save(MODELS_DIR)
        registry[TICKER][h_key]["XGBoost"] = {
            "status": "SUCCESS",
            "artifact": str(art_path),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"   ✅ XGBoost    saved → {art_path.name}  ({time.time()-t0:.1f}s)")
    except Exception as e:
        registry[TICKER][h_key]["XGBoost"] = {"status": "FAILED", "error": str(e)}
        print(f"   ❌ XGBoost    FAILED: {e}")

    # 4. LSTM -----------------------------------------------------------------
    t0 = time.time()
    try:
        lstm = LSTMForecastModel(ticker=TICKER, horizon=horizon, epochs=12, batch_size=32)
        lstm.fit(train_df=train_df, feature_cols=avail_features, target_col=target_col, val_df=val_df)
        art_path = lstm.save(MODELS_DIR)
        registry[TICKER][h_key]["LSTM"] = {
            "status": "SUCCESS",
            "artifact": str(art_path),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"   ✅ LSTM       saved → {art_path.name}  ({time.time()-t0:.1f}s)")
    except Exception as e:
        registry[TICKER][h_key]["LSTM"] = {"status": "FAILED", "error": str(e)}
        print(f"   ❌ LSTM       FAILED: {e}")

    # 5. GRU ------------------------------------------------------------------
    t0 = time.time()
    try:
        gru = GRUForecastModel(ticker=TICKER, horizon=horizon, epochs=12, batch_size=32)
        gru.fit(train_df=train_df, feature_cols=avail_features, target_col=target_col, val_df=val_df)
        art_path = gru.save(MODELS_DIR)
        registry[TICKER][h_key]["GRU"] = {
            "status": "SUCCESS",
            "artifact": str(art_path),
            "elapsed_s": round(time.time() - t0, 1),
        }
        print(f"   ✅ GRU        saved → {art_path.name}  ({time.time()-t0:.1f}s)")
    except Exception as e:
        registry[TICKER][h_key]["GRU"] = {"status": "FAILED", "error": str(e)}
        print(f"   ❌ GRU        FAILED: {e}")

# ── Save registry ─────────────────────────────────────────────────────────────
reg_path = MODELS_DIR / "training_registry_tatamotors.json"
with open(reg_path, "w") as f:
    json.dump({"updated_at": datetime.now(timezone.utc).isoformat(), "models": registry}, f, indent=2)

total_elapsed = time.time() - start_total
print(f"\n{'='*60}")
print(f"  TRAINING COMPLETE — {total_elapsed/60:.1f} minutes total")
print(f"  Registry saved → {reg_path}")
print(f"{'='*60}")

# ── Summary ───────────────────────────────────────────────────────────────────
successes, failures = 0, 0
for h_key, models in registry[TICKER].items():
    for m_name, m_info in models.items():
        if m_info.get("status") == "SUCCESS":
            successes += 1
        else:
            failures += 1
            print(f"  ⚠️  {m_name} {h_key}: {m_info.get('error','unknown error')}")

print(f"\n  ✅ Successful: {successes}/15   ❌ Failed: {failures}/15")
print("  Proceed to run 03_sync_artifacts.py")
