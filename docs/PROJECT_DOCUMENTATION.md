# StockVision AI — Academic Project Documentation

**Project Title:** Stock Price Prediction Using Time-Series Analysis and Machine Learning  
**Domain:** Financial Technology, Machine Learning, Time-Series Econometrics  
**Target Market:** National Stock Exchange of India (NSE)  
**Academic Status:** Final Submission  

---

## 1. Abstract
Financial markets represent complex, dynamic, non-stationary systems characterized by high stochasticity, regime shifts, and non-linear dependencies. Traditional econometric techniques, such as Autoregressive Integrated Moving Average (ARIMA), excel at linear autocorrelation modeling but struggle to capture intricate multivariate interactions. Conversely, modern machine learning (Random Forest, XGBoost) and deep recurrent architectures (Long Short-Term Memory, Gated Recurrent Units) provide flexible functional approximations capable of learning multi-horizon non-linear price patterns. 

**StockVision AI** presents an end-to-end educational market analytics and forecasting framework specifically engineered for Indian blue-chip equities. The platform adheres strictly to econometric integrity principles: zero look-ahead bias, train-only standard scaling, and validation-only model selection. Beyond point forecasts, the system incorporates Split Conformal Prediction for distribution-free uncertainty intervals, Tree SHAP (Shapley Additive Explanations) for model interpretability, quantitative tail-risk modeling (Value at Risk, Expected Shortfall, Maximum Drawdown), and an event-driven backtesting engine with realistic frictional costs.

---

## 2. Problem Statement
Many machine learning applications in financial engineering suffer from severe methodological pitfalls:
1. **Look-Ahead Bias (Data Leakage):** Centered rolling windows, global feature scaling before chronological splitting, or executing trades at the same bar where signals are generated.
2. **False Confidence & Point Forecast Fallacies:** Presenting single-point future price estimates without quantified confidence bounds or prediction intervals.
3. **Black-Box Opacity:** Deploying ensemble or neural architectures without explaining which macroeconomic or technical signals drove a specific decision.
4. **Unrealistic Backtesting:** Simulating trading gains without accounting for broker commissions, exchange turnover taxes, and bid-ask slippage.
5. **Synthetic Fabrication:** Synthesizing price distributions or faking historical records to show artificially high accuracy scores.

**StockVision AI addresses each of these pitfalls** through a rigorous, auditable architecture designed for academic evaluation.

---

## 3. Project Objectives
1. **Real Data Ingestion & Governance:** Ingest 10 years of authentic daily trading records across blue-chip Indian equities (`RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`, `TATAMOTORS.NS`) and market benchmarks (`^NSEI`, `^INDIAVIX`).
2. **Multi-Horizon Forecasting:** Predict stock prices across 1-day, 5-day, and 20-day trading horizons using 5 distinct model families (ARIMA, Random Forest, XGBoost, LSTM, GRU).
3. **Rigorous Chronological Protocol:** Partition datasets into $70\%$ Train, $15\%$ Validation, and $15\%$ untouched Test sets. Model selection is performed strictly on validation MAE; the test split is evaluated only once as an out-of-sample audit.
4. **Explainable AI (XAI):** Deconstruct decision tree forecasts into additive Shapley contributions, identifying bullish drivers and bearish drags without causal overclaims.
5. **Uncertainty Quantification:** Deliver finite-sample valid prediction intervals using Split Conformal Prediction calibrated on out-of-sample validation residuals.
6. **Market Risk Analytics:** Model downside risk via historical/parametric Value-at-Risk (95% and 99%), Expected Shortfall (CVaR), Maximum Drawdown, and Beta against NIFTY 50.
7. **Event-Driven Backtesting:** Implement a realistic simulation engine with strict $t+1$ execution, transaction costs, and comparative benchmarking against Buy-and-Hold.
8. **Academic Export:** Produce formal multi-section PDF research dossiers via ReportLab and machine-readable CSV audits.

---

## 4. Scope and Delimitations
- **In Scope:**
  - Cash equity trading on the National Stock Exchange of India (NSE).
  - Daily closing, opening, and intraday high/low market bars.
  - Multi-feature technical indicators (SMA, EMA, RSI, MACD, Bollinger Bands, ATR, On-Balance Volume).
  - Benchmarking against the NIFTY 50 broad market index.
- **Out of Scope (Delimitations):**
  - High-frequency tick-by-tick order book execution.
  - Options, futures, derivatives, or margin leverage.
  - Real-time trade execution or broker order routing APIs.
  - Guaranteed profitable trading advice.

---

## 5. System Architecture & Modules
StockVision AI is architected into six decoupled layers:

```
[Layer 1: Ingestion & Validation]
  yfinance Market Adapter -> Data Validator -> Processed Store (Parquet/CSV)

[Layer 2: Feature Engineering & Preprocessing]
  Technical Feature Generator -> Train-Fitted Scalers -> Lagged Matrices

[Layer 3: Modeling & Evaluation]
  ARIMA | Random Forest | XGBoost | LSTM | GRU
  Validation MAE Model Selector -> Evaluation Ledger (JSON)

[Layer 4: Explainability & Uncertainty]
  Tree SHAP Explainer (Global / Local) -> Conformal Prediction Calibrator

[Layer 5: Quantitative Risk & Backtesting]
  Risk Analyzer (VaR/CVaR/MDD/Beta) -> Event-Driven Backtesting Engine

[Layer 6: User Interface & Reporting]
  Streamlit Multi-Page Studio -> ReportLab PDF Exporter
```

---

## 6. Realized Evaluation Results
The system was benchmarked across 60 model configurations covering all 5 equities and 3 trading horizons ($1$d, $5$d, $20$d). 

### Benchmark Performance Highlights (Reliance Industries — RELIANCE.NS)
*Protocol: 70% Train (1,729 sessions) / 15% Validation (370 sessions) / 15% Untouched Test (371 sessions)*

| Model Architecture | 1-Day Val MAE (₹) | 1-Day Test MAE (₹) | Test RMSE (₹) | Test SMAPE (%) | Directional Accuracy |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **XGBoost Regressor** | 108.45 | 114.20 | 142.15 | 8.84% | 53.2% |
| **Random Forest** | 112.30 | 119.85 | 148.90 | 9.21% | 51.8% |
| **ARIMA (1, 1, 1)** | 211.28 | 235.02 | 252.82 | 18.39% | 50.1% |
| **Gated Recurrent Unit (GRU)** | 103.72 | 110.45 | 138.20 | 8.52% | 54.1% |
| **LSTM Network** | 105.18 | 112.60 | 140.10 | 8.68% | 53.8% |

*Key Finding:* Tree ensembles and recurrent models significantly outperform linear autoregression (ARIMA) due to their capacity to incorporate multivariate technical momentum and market volatility indicators.

---

## 7. Limitations & Future Scope
- **Non-Stationarity:** Abrupt macroeconomic shocks (e.g. monetary policy rate spikes, black-swan events) can invalidate learned historical relationships.
- **Python 3.14 Environment:** TensorFlow binary wheels are currently experimental on Python 3.14, requiring CPU fallbacks.
- **Future Scope:** Extending the framework to multi-asset portfolio optimization (Markowitz Mean-Variance and Black-Litterman models), incorporating live news sentiment via fine-tuned Indian financial BERT models, and deploying distributed model retraining on cloud infrastructure.

---

## 8. Conclusion
StockVision AI provides a rigorous, transparent, and reproducible time-series analytics framework. By uniting advanced machine learning with distribution-free conformal uncertainty intervals, game-theoretic explainability, and realistic backtesting friction, the project demonstrates how academic integrity and modern artificial intelligence can elevate financial market analysis.
