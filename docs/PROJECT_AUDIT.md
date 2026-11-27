# StockVision AI — Comprehensive Project Audit (Phase 1)

> **Document Version:** 1.0.0  
> **Date:** 2026-11-23  
> **Status:** Phase 1 Complete — Pending User Approval for Phase 2  
> **Project Root:** `Stock Price Prediction Using Time-Series Analysis and Machine Learning`

---

## 1. Executive Summary

StockVision AI is an educational time-series analytics and stock price forecasting platform for Indian equities (National Stock Exchange). An exhaustive technical inspection was performed across the workspace covering directory structure, Python runtimes, dependency packages, dataset files, pre-trained model artifacts, evaluation metrics, test suites, and remote Colab/WSL2 integration prerequisites.

The core application is fully functional locally with a multi-page Streamlit analytical studio running live at `http://localhost:8501`. All 68 automated unit tests pass. However, several critical findings require repair:
1. **Tata Motors Ticker Demerger:** The original ticker `TATAMOTORS.NS` returns 404 (delisted/unquoted) on Yahoo Finance because Tata Motors completed a corporate demerger into Passenger Vehicles (`TMPV.NS`) and Commercial Vehicles (`TMCV.NS`). The entire 30+ year historical data was transferred to `TMPV.NS`.
2. **Missing 5th Stock Models:** Due to the above data unavailability, only 4 stocks (RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS) have features and trained models (60 models total). Tata Motors has 0 models.
3. **Hardcoded Absolute Paths:** Model metadata files (`*_meta.json`) and dataset inventory JSON files contain absolute Windows paths from a prior workspace location (`C:\Users\rdnjk\Downloads\StockVision_AI_Small_Prompts\...`).
4. **WSL2 Environment:** The Windows Subsystem for Linux (WSL) is not yet installed on this host (`wsl.exe --install` required).

---

## 2. Confirmed Findings

### 2.1 Workspace & Repository Architecture
- **Active Application Root:** `Stock Price Prediction Using Time-Series Analysis and Machine Learning` contains the complete application (`app.py`, `config.py`, `pages/` [10 views], `src/` [data, models, backtesting, utils], `artifacts/`, `data/`, `reports/`, `tests/`, and `docs/`).
- **Secondary Folder:** `Stock-Prediction-Models-master/` is an empty stub directory containing only a 0-byte `README.md`. It is not part of the active system and should remain untouched or ignored.
- **Git State:** A git repository exists with untracked files and zero commits. No secrets or credentials are staged.

### 2.2 Python Environment & Dependencies
- **Interpreter:** Python 3.14.3 (64-bit Windows), Pip 25.3.
- **Installed Packages:**
  - `streamlit` 1.67.0
  - `pandas` 3.1.1, `numpy` 2.5.5, `scipy` 1.18.1
  - `scikit-learn` 1.9.1, `xgboost` 3.4.1, `statsmodels` 0.15.0
  - `tensorflow` 2.22.0rc1 (CPU oneDNN mode enabled)
  - `shap` 0.54.1, `reportlab` 5.0.1, `yfinance` 1.8.0, `pytest` 9.2.0
- **Sandbox Dynamic Linking:** In standard sandboxed terminal execution, OpenMP (`vcomp140.dll` via `ctypes.WinDLL`) encounters Windows sandbox token restrictions (`[WinError 1114]`). Outside the sandbox (`BypassSandbox: true`), all libraries load seamlessly and without error.

### 2.3 Live Web Dashboard Status
- **Process:** Streamlit background daemon running on `http://localhost:8501` (HTTP status code `200 OK`).
- **Active Navigation:** All 10 analytical sub-pages (`1_Overview.py` through `10_Reports_and_Quality.py`) compile cleanly and render verified real-data market telemetry.

### 2.4 Data Pipeline & Tata Motors Corporate Action Audit
- **Monitored Asset Universe:**
  - `RELIANCE.NS`: 2,471 sessions (2016-11-16 to 2026-11-15), 56 features generated. Status: **SUCCESS**
  - `TCS.NS`: 2,471 sessions (2016-11-16 to 2026-11-15), 56 features generated. Status: **SUCCESS**
  - `INFY.NS`: 2,471 sessions (2016-11-16 to 2026-11-15), 56 features generated. Status: **SUCCESS**
  - `HDFCBANK.NS`: 2,471 sessions (2016-11-16 to 2026-11-15), 56 features generated. Status: **SUCCESS**
  - `^NSEI` (NIFTY 50 Benchmark): 2,466 sessions. Status: **SUCCESS**
  - `^BSESN` (SENSEX Benchmark): 2,463 sessions. Status: **SUCCESS**
  - `^INDIAVIX` (Volatility Index): 2,471 sessions. Status: **SUCCESS**
  - `TATAMOTORS.NS`: **UNAVAILABLE** (0 raw rows, 0 features).
- **Tata Motors Demerger Root Cause:**
  - Live query to Yahoo Finance returned: `HTTP Error 404: Quote not found for symbol: TATAMOTORS.NS`.
  - Corporate investigation confirmed Tata Motors completed a demerger into **Tata Motors Passenger Vehicles Limited** (`TMPV.NS`) and **TML Commercial Vehicles Limited** (`TMCV.NS`).
  - Yahoo Finance migrated the continuous 35-year historical price series (9,055 daily records from 1991-01-02 to 2026-11-20) to `TMPV.NS`.

### 2.5 Model Artifacts & Scaler Audit
- **Total Trained Artifacts:** 60 models across 4 equities:
  - 12 ARIMA models (`.joblib`)
  - 12 Random Forest models (`.joblib`)
  - 12 XGBoost models (`.joblib`)
  - 12 Sequential LSTM neural networks (`.keras`)
  - 12 Sequential GRU neural networks (`.keras`)
- **Missing Models:** 15 models for `TATAMOTORS.NS` (1d, 5d, 20d across all 5 architectures).
- **Inference Verification:** Real forward inference was executed and confirmed on all 5 architectures for 1d, 5d, and 20d horizons.
- **Portability Flaw:** Metadata files (`*_meta.json`) record the previous workspace directory:
  `C:\Users\rdnjk\Downloads\StockVision_AI_Small_Prompts\Stock Price Prediction Using Time-Series Analysis and Machine Learning\artifacts\...`
  While runtime candidate path fallback was patched in `xgboost_model.py` and `random_forest_model.py`, the JSON files themselves remain hardcoded and should be normalized.

### 2.6 Methodological Integrity & Metric Audit
- **Time-Series Split Protocol:** Strict chronological 70% Train / 15% Validation / 15% Test partition.
- **Zero Future Leakage:** Scaling transformers (`StandardScaler`, `MinMaxScaler`) are fitted strictly on the first 70% ($X_{train}$) and transformed forward.
- **Model Selection Protocol:** For each asset and horizon, the best model is determined purely by lowest Validation MAE. The final 15% test set is untouched during selection.
- **Explanation of Negative $R^2$:**
  - In `evaluation_results.json`, multiple models exhibit negative $R^2$ values (e.g., -1.4, -3.5) on validation and test partitions.
  - In financial econometrics, stock prices are non-stationary $I(1)$ series with structural drift. Standard $R^2 = 1 - \frac{\text{MSE}}{\text{Var}(y)}$ uses the out-of-sample sample mean $\bar{y}$ as the baseline predictor. If the price drifts significantly between partitions, the out-of-sample variance $\text{Var}(y)$ can be substantially smaller than squared forecasting errors, resulting in negative $R^2$.
  - This is an honest empirical property of financial time series and is properly explained in `pages/5_Model_Lab.py` rather than concealed with synthetic metrics.

### 2.7 Automated Test Suite
- Comprehensive execution was performed across all 11 test modules:
  - `tests/test_smoke.py`: 9/9 passed
  - `tests/test_data_pipeline.py`: 9/9 passed
  - `tests/test_features.py`: 8/8 passed
  - `tests/test_news_sentiment.py`: 7/7 passed
  - `tests/test_evaluation.py`: 5/5 passed
  - `tests/test_baseline_models.py`: 5/5 passed
  - `tests/test_recurrent_models.py`: 5/5 passed
  - `tests/test_backtesting.py`: 6/6 passed
  - `tests/test_xai_and_risk.py`: 5/5 passed
  - `tests/test_report_generator.py`: 3/3 passed
  - `tests/test_ui_pages.py`: 6/6 passed
- **Result:** **68 passed in total, 0 failed.**

### 2.8 Remote Colab & WSL2 State
- Command `wsl -l -v` returned: `The Windows Subsystem for Linux is not installed.`
- Command `colab` CLI check returned: Not found in Windows environment.

---

## 3. Unverified Concerns & Risks

1. **WSL2 Installation Permission Gate:** Installing WSL2 (`wsl --install -d Ubuntu`) requires Windows administrator elevation and virtualization support (Hyper-V / Virtual Machine Platform). If system reboot is mandated by Windows, it will interrupt the active terminal session.
2. **Google Colab CLI Availability & Auth:** The official Google Colab CLI requires interactive Google authentication (browser login or OAuth token). In headless environments, token transmission must be handled securely.
3. **Corporate Demerger Price Continuity:** While `TMPV.NS` retains the continuous historical series on Yahoo Finance, we must verify that its split adjustment aligns with standard NSE adjusted prices to ensure no artificial price discontinuity occurs.

---

## 4. Prioritized Repair & Integration Roadmap

| Priority | Phase | Action Item | Target Files |
| :--- | :--- | :--- | :--- |
| **P0** | **Phase 2: Local Repairs** | Normalize all hardcoded absolute Windows paths in model metadata and dataset inventory JSONs to relative/dynamic paths. | `artifacts/models/*_meta.json`, `data/metadata/*.json` |
| **P1** | **Phase 3: Data Ingestion** | Ingest historical series for Tata Motors via `TMPV.NS` (with asset aliasing so the UI seamlessly reflects Tata Motors), compute technical features, and update inventory. | `src/data/pipeline.py`, `config.py`, `data/` |
| **P2** | **Phase 4: Evaluation** | Benchmark and evaluate existing models, audit naive persistence baselines, and verify metric leaderboards. | `src/models/evaluation.py`, `artifacts/models/evaluation_results.json` |
| **P3** | **Phase 5: WSL2 & Colab** | Check/configure WSL2 environment or Colab CLI runner; structure `colab/` directory with self-contained, reproducible training scripts for GPU training. | `colab/`, `docs/COLAB_GPU_SETUP.md` |
| **P4** | **Phase 6: Remote Training** | Train the missing 15 models for Tata Motors (or select deep learning architectures on Colab GPU); sync back weights, scalers, and evaluation metrics. | `artifacts/models/`, `artifacts/scalers/` |
| **P5** | **Phase 7: Final QA** | Run end-to-end regression tests across all 5 assets; generate PDF dossiers; update faculty viva guides and documentation. | `docs/`, `tests/` |

---

## 5. Exact First Commands for Phase 2

Upon user approval, Phase 2 will execute the following concrete operations:

1. **Path Normalization Script:**
   ```powershell
   python -c "
   import json, glob
   from pathlib import Path
   import config

   for meta_p in glob.glob('artifacts/models/*_meta.json'):
       with open(meta_p, 'r', encoding='utf-8') as f:
           d = json.load(f)
       # Strip old hardcoded absolute paths
       if 'artifact_path' in d and d['artifact_path']:
           d['artifact_path'] = Path(d['artifact_path']).name
       if 'scaler_path' in d and d['scaler_path']:
           d['scaler_path'] = Path(d['scaler_path']).name
       with open(meta_p, 'w', encoding='utf-8') as f:
           json.dump(d, f, indent=2)
   print('Metadata paths normalized.')
   "
   ```
2. **Dataset Inventory Normalization:**
   Update `data/metadata/dataset_inventory.json` and `data/metadata/data_quality_report.json` to store relative file paths.
3. **Verify App & Model Loaders:**
   Run full unit tests to verify that path resolution remains 100% stable across all models.

---

> **Gate Requirement:** Antigravity has paused at Phase 1. Awaiting user approval to proceed with Phase 2 (Local Repairs).
