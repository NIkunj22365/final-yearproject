# StockVision AI — Academic Limitations, Ethics & Governance Statement

**Ethical Mandate, Regulatory Disclaimers, and Methodological Boundaries**  
*Title: Stock Price Prediction Using Time-Series Analysis and Machine Learning*

---

## 1. Academic Educational Notice (Mandatory Disclaimer)

**StockVision AI is exclusively an educational and research project.**  
- It is **NOT** a registered investment advisory service under the Securities and Exchange Board of India (SEBI) or any other regulatory jurisdiction.
- It is **NOT** a broker, an automated algorithmic trading engine, or a portfolio execution mechanism.
- None of the predictions, technical indicators, backtest results, or risk ratings produced by this system constitute investment advice, financial planning, or a solicitation to buy or sell securities.
- Trading in financial equities, derivatives, and commodities carries substantial risk of permanent capital loss. Users must never allocate real financial capital based on outputs from this software.

---

## 2. Epistemic Uncertainty & Prediction Boundaries

1. **Market Non-Stationarity:**  
   Financial time-series data violates the fundamental machine learning assumption that training and test samples are drawn from Independent and Identically Distributed (I.I.D.) distributions. Market dynamics undergo regime shifts caused by monetary policy changes, macroeconomic inflation, geopolitical tensions, and structural industry disruptions. Historical price patterns may lose predictive validity during unprecedented market events.

2. **Reflexivity and Market Efficiency:**  
   According to the Efficient Market Hypothesis (EMH) and George Soros’s Theory of Reflexivity, market participants actively incorporate information into price quotes. If a machine learning pattern becomes widely exploited, market arbitrage eliminates the signal. Retrospective predictions cannot anticipate how market participants will react to future events.

3. **Conformal Prediction Limitations:**  
   While Split Conformal Prediction provides theoretical marginal coverage guarantees under exchangeability, financial return series exhibit temporal dependency (volatility clustering). Consequently, empirical coverage during periods of severe market turbulence may diverge from nominal levels. Prediction intervals must be viewed as diagnostic error bands rather than deterministic future trading ranges.

---

## 3. Backtesting Caveats & Simulation Friction

1. **Survivorship Bias:**  
   The current stock universe consists of five leading, resilient Indian corporate giants (e.g. Reliance Industries, TCS). Testing strategies exclusively on long-term surviving blue-chip assets naturally inflates historical performance, as it omits distressed or delisted firms that failed during the sample window.

2. **Execution Timing & Slippage:**  
   Although the backtest engine enforces next-bar ($t+1$) execution with 0.05% slippage, simulated fills assume infinite market liquidity. In actual live markets, large block orders experience variable market impact depending on order book depth, bid-ask spread expansion, and exchange queue prioritization.

3. **Overfitting to Sample History:**  
   Repeatedly testing and optimizing indicator parameters (e.g. tuning fast/slow SMA windows on historical data) risks data mining bias. Past simulated gains are not indicative of future market performance.

---

## 4. Data Rights, Privacy & Licensing

- **Data Attribution:** All historical stock quotes and benchmark series are ingested from Yahoo Finance via the `yfinance` open-source adapter. Data is retrieved strictly for academic coursework, scientific inquiry, and non-commercial educational demonstration.
- **Privacy Protection:** The application does not store, collect, or transmit any user personal identification information (PII) or financial account credentials.
- **Open Source Licensing:** StockVision AI is provided under the permissive MIT License for academic research.
