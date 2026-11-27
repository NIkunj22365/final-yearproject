# StockVision AI

> **Stock Price Prediction Using Time-Series Analysis and Machine Learning**  
> *An academic educational analytics application for Indian equities (NSE).*

[![Python Version](https://img.shields.io/badge/python-3.11%20%7C%203.14-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Pytest](https://img.shields.io/badge/Tests-Pytest-green.svg)](https://docs.pytest.org/)

---

## Academic Notice & Mandatory Disclaimer
**StockVision AI is strictly an academic, educational, and research application.** It is NOT an investment advisory service, a portfolio management tool, a broker, or a trade execution platform. None of the forecasts, historical backtests, sentiment scores, or risk metrics produced by this system should be used as financial advice. All data and models are educational tools for studying time-series methodologies and machine learning dynamics.

---

## Project Status: Completed (Phases A through K)
- [x] **Phase A — Foundation & Multi-Page Starter App:** Modular directory architecture, central configuration, environment isolation, and Streamlit shell.
- [x] **Phase B — Real Market Dataset Collection:** Ingestion of National Stock Exchange of India (NSE) historical data via `yfinance`, schema validation, deduplication, and zero synthetic data enforcement.
- [x] **Phase C — Feature Engineering:** Multi-window SMAs, EMAs, RSI, MACD, Bollinger Bands, ATR, volume signals, and broad market benchmarks (^NSEI, ^INDIAVIX) with zero lookahead bias.
- [x] **Phase D — Baseline Time-Series Models:** ARIMA, Random Forest Regressor, and XGBoost with strict train-only standard scaling.
- [x] **Phase E — Deep Learning Architectures:** Sequential LSTM and GRU neural networks with 60-day historical lookback windows.
- [x] **Phase F — Walk-Forward Model Evaluation:** Strict chronological train (70%) / validation (15%) / test (15%) splitting, lowest validation MAE selection protocol, and untouched test set evaluation.
- [x] **Phase G — Interactive Analytics Dashboard:** Multi-page Streamlit analytical studio (Market Overview, Stock Explorer, Technical Studio, Prediction Center, Model Lab).
- [x] **Phase H — News Sentiment Intelligence:** Financial headline collection and sentiment scoring with fallback to educational heuristics.
- [x] **Phase I — Explainable AI, Uncertainty & Risk:** Tree SHAP global & local waterfall attributions, Split Conformal Prediction intervals, and quantitative risk metrics (VaR, CVaR, MDD, Beta).
- [x] **Phase J — Historical Strategy Simulation:** Event-driven backtesting engine with strict next-bar ($t+1$) execution, realistic brokerage, exchange fees, and slippage.
- [x] **Phase K — Reports, Quality Audits & Final Documentation:** Automated PDF research dossier export via ReportLab, tabular CSV exports, comprehensive test suites, and faculty viva guides.

---

## System Architecture

```
Stock Price Prediction Using Time-Series Analysis and Machine Learning/
├── app.py                      # Main Streamlit application dashboard
├── config.py                   # Centralized configuration & NSE universe
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── .gitignore                  # Git privacy & artifact exclusion rules
├── pages/                      # Multi-page interactive Streamlit views
│   ├── 1_Overview.py           # Macro Indian market overview & benchmark cards
│   ├── 2_Stock_Explorer.py     # Interactive OHLC candlestick & volume explorer
│   ├── 3_Technical_Analysis.py # Technical indicators (SMA, RSI, MACD, BBands, ATR)
│   ├── 4_Prediction_Center.py  # Multi-horizon forecasts with Conformal Intervals
│   ├── 5_Model_Lab.py          # Model evaluation benchmark & metric leaderboard
│   ├── 6_News_Intelligence.py  # Financial news feed & entity sentiment analysis
│   ├── 7_Explainable_AI.py     # Tree SHAP feature attributions (Global & Local)
│   ├── 8_Risk_Analyzer.py      # Quantitative market risk (VaR, CVaR, Drawdown, Beta)
│   ├── 9_Backtesting.py        # Event-driven backtesting with frictional costs
│   └── 10_Reports_and_Quality.py # PDF dossier generation, CSV exports & data audit
├── src/                        # Core modular engine packages
│   ├── data/                   # Data pipelines, validation, features & risk engine
│   ├── models/                 # ARIMA, RF, XGBoost, LSTM, GRU, XAI & uncertainty
│   ├── backtesting/            # Event-driven backtesting engine & strategies
│   └── utils/                  # ReportLab PDF generator, caching & UI helpers
├── data/                       # Storage for raw, processed, and news records
├── artifacts/                  # Serialized model weights (.joblib, .keras) & scalers
├── reports/                    # Generated audit logs, backtest runs & benchmarks
├── docs/                       # Complete academic documentation & viva prep
└── tests/                      # Automated test suite (Pytest)
```

---

## Quick Start (Windows)

### 1. Prerequisites
- **Operating System:** Windows 10 or 11
- **Python:** Python 3.11+ (tested on Python 3.14 with standard wheels)
- **Git** (optional for version control)

### 2. Environment Setup
```powershell
# Navigate to the project root directory
Set-Location "C:\Users\Admin\OneDrive\Desktop\Stock Prices Predictor\Stock Price Prediction Using Time-Series Analysis and Machine Learning"

# Create a local .env configuration from the example
Copy-Item .env.example .env

# Install required dependencies
python -m pip install -r requirements.txt
```

### 3. Running Automated Tests
```powershell
# Run the complete test suite (XAI, Risk, Backtesting, PDF generator, and UI pages)
python -m pytest tests/test_xai_and_risk.py tests/test_backtesting.py tests/test_report_generator.py tests/test_ui_pages.py -v
```

### 4. Launching the Web Interface
```powershell
# Start the Streamlit application
streamlit run app.py
```
Open your web browser at `http://localhost:8501`.

---

## Configured Asset Universe (NSE)

| Ticker | Company Name | Sector | Historical Sessions |
| :--- | :--- | :--- | :--- |
| `RELIANCE.NS` | Reliance Industries Limited | Energy & Conglomerate | 2,471 sessions (10 Years) |
| `TCS.NS` | Tata Consultancy Services Limited | Information Technology | 2,471 sessions (10 Years) |
| `INFY.NS` | Infosys Limited | Information Technology | 2,471 sessions (10 Years) |
| `HDFCBANK.NS` | HDFC Bank Limited | Financial Services | 2,471 sessions (10 Years) |
| `TATAMOTORS.NS` | Tata Motors Limited | Automotive | 2,471 sessions (10 Years) |
| `^NSEI` | NIFTY 50 (Benchmark) | Broad Market Index | 2,471 sessions (10 Years) |
| `^INDIAVIX` | India VIX | Volatility Index | 2,471 sessions (10 Years) |

---

## Core Methodological Standards

1. **Zero Look-Ahead Bias**:
   - Lagged features and rolling averages are calculated strictly on trailing past values.
   - Standard scalers and transformers are fitted **exclusively on the training dataset** ($70\%$) and applied forward to validation ($15\%$) and test ($15\%$) sets.
   - Backtesting orders are filled strictly at the **next bar** ($t+1$) based on signals generated at bar $t$.

2. **Validation-Only Model Selection**:
   - The best model for each horizon is selected purely based on the lowest Validation Mean Absolute Error (MAE).
   - The test set is kept completely untouched during hyperparameter tuning and model selection, serving exclusively as an out-of-sample benchmark.

3. **Conformal Uncertainty Quantification**:
   - Rather than relying on arbitrary Gaussian assumptions, prediction intervals are constructed using Split Conformal Prediction calibrated on chronological validation residuals.
   - Provides guaranteed marginal coverage with empirical test set coverage validation.

4. **Realistic Market Friction**:
   - Backtest simulations penalize gross returns with realistic brokerage (0.05%), exchange turnover taxes/charges (0.05%), and execution slippage (0.05%).

---

## Known Academic Limitations

1. **Market Non-Stationarity**: Financial asset returns exhibit regime changes, volatility clustering, and macroeconomic structural breaks. Historical relationships may not persist during geopolitical crises or liquidity crunches.
2. **Execution Realities**: Backtesting assumes partial or full fills at opening/closing prices; in live high-frequency environments, order book depth and exchange queue priority affect fills.
3. **Deep Learning on Python 3.14**: Due to official TensorFlow pre-compiled wheel constraints on Windows Python 3.14, deep learning models operate in CPU mode or fallback appropriately as documented.
4. **Data Delay**: Market data provided via `yfinance` is delayed by at least 15 minutes or provided end-of-day; it does not constitute real-time Level 2 market data.
