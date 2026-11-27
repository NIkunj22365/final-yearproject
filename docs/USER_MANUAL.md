# StockVision AI — User Manual & Operational Guide

**How to Run and Navigate Every Page of the Application**  
*Title: Stock Price Prediction Using Time-Series Analysis and Machine Learning*

---

## 1. Quick Launch Instructions

From PowerShell on Windows:
```powershell
# Navigate to the project root directory
Set-Location "C:\Users\Admin\OneDrive\Desktop\Stock Prices Predictor\Stock Price Prediction Using Time-Series Analysis and Machine Learning"

# Launch the Streamlit Web Application
streamlit run app.py
```
Open your browser at `http://localhost:8501`.

---

## 2. Navigating the Multi-Page Application

The sidebar provides access to all 10 specialized analytical views:

### Page 0: Home Dashboard (`app.py`)
- **Purpose:** System health, monitored universe summary, and project roadmap.
- **Key Features:** Quick navigation cards, data pipeline status indicator, and real-time equity snapshot.

### Page 1: Market Overview (`pages/1_Overview.py`)
- **Purpose:** Broad Indian market overview and benchmark comparison.
- **Key Features:** NIFTY 50 (`^NSEI`), SENSEX (`^BSESN`), and India VIX (`^INDIAVIX`) cards, sector distribution, and normalized multi-asset performance comparison charts.

### Page 2: Stock Explorer (`pages/2_Stock_Explorer.py`)
- **Purpose:** Deep-dive historical inspection of a single equity.
- **Key Features:** Interactive OHLC candlestick chart with volume bars, historical date range filtering, 52-week high/low metrics, and summary descriptive statistics.

### Page 3: Technical Studio (`pages/3_Technical_Analysis.py`)
- **Purpose:** Multi-indicator technical analysis workspace.
- **Key Features:** Overlaid moving averages (SMA 20, SMA 50, SMA 200), RSI momentum oscillator with oversold (30) / overbought (70) bands, MACD histogram, Bollinger Bands channel, and Average True Range (ATR).

### Page 4: Prediction Center (`pages/4_Prediction_Center.py`)
- **Purpose:** Multi-horizon forecast generator with calibrated prediction intervals.
- **Key Features:** 
  - Horizon selector (1, 5, or 20 trading days).
  - Model selection mode: "Auto-Select Best (Validation MAE)" or manual algorithm selection.
  - Conformal Prediction Interval banner displaying 90% expected price bounds and empirical test set coverage.
  - Interactive historical price chart extended with projected future forecast line.

### Page 5: Model Lab Benchmark (`pages/5_Model_Lab.py`)
- **Purpose:** Comparative audit of all trained forecasting models.
- **Key Features:** Leaderboard sorted by Validation MAE, actual-vs-predicted scatter plots, error distribution histograms, and multi-metric comparison across ARIMA, Random Forest, XGBoost, LSTM, and GRU.

### Page 6: News Intelligence (`pages/6_News_Intelligence.py`)
- **Purpose:** Market news monitoring and headline sentiment scoring.
- **Key Features:** Financial news feed, entity sentiment distribution (Positive, Neutral, Negative), and time-stamped headline audits.

### Page 7: Explainable AI (`pages/7_Explainable_AI.py`)
- **Purpose:** Cooperative game-theoretic interpretability via Tree SHAP.
- **Key Features:**
  - Global Feature Importance bar chart showing top driving predictors (e.g. `SMA_20`, `RSI_14`, `ATR_14`).
  - Local Forecast Breakdown (Waterfall Attribution) for any historical session, deconstructing the forecast into expected base price, positive bullish contributions, and negative bearish drags.

### Page 8: Risk & Volatility Analyzer (`pages/8_Risk_Analyzer.py`)
- **Purpose:** Quantitative downside risk and benchmark sensitivity analysis.
- **Key Features:** Annualized historical volatility ($\sigma$), Historical & Parametric Value-at-Risk (95% & 99%), Expected Shortfall (CVaR 95%), Underwater Peak-to-Trough Drawdown curve, and Beta ($\beta$) regression against NIFTY 50.

### Page 9: Historical Backtesting (`pages/9_Backtesting.py`)
- **Purpose:** Event-driven trading strategy simulation with realistic friction.
- **Key Features:**
  - Configurable initial capital, brokerage %, tax %, and execution slippage %.
  - Strategies: Moving Average Crossover (Fast/Slow SMA) and RSI Mean Reversion.
  - Comparative equity growth chart vs Buy & Hold and NIFTY 50.
  - Complete trade execution log with trade ID, entry/exit prices, fees paid, and net PnL.
  - Audit export button saving simulation parameters and logs to `reports/backtests/`.

### Page 10: Reports & Quality Governance (`pages/10_Reports_and_Quality.py`)
- **Purpose:** Academic PDF research dossier generation and tabular CSV exports.
- **Key Features:**
  - One-click "Generate PDF Dossier" compiling multi-page ReportLab academic reports.
  - CSV exports for dataset inventory, model benchmark tables, and quality audits.
  - Data dictionary and schema documentation viewer.
