# StockVision AI — Dataset Documentation & Governance Card

**Academic Reference Document: Data Origins, Quality Audits, and Schema Definitions**  
*Title: Stock Price Prediction Using Time-Series Analysis and Machine Learning*

---

## 1. Dataset Overview & Verified Ingestion Records

All market data utilized in StockVision AI is obtained from the **National Stock Exchange of India (NSE)** via the `yfinance` market data provider adapter. **Zero synthetic or simulated data is ever presented as real market data.**

### Actual Ingested Universe Snapshot
*Audited Historical Period: 10 Years (November 16, 2016 – November 15, 2026)*

| Symbol | Company / Index Name | Sector / Category | Ingested Rows | Start Date | End Date | Ingestion Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `RELIANCE.NS` | Reliance Industries Limited | Energy & Conglomerate | 2,471 | 2016-11-16 | 2026-11-15 | Verified & Ingested |
| `TCS.NS` | Tata Consultancy Services Limited | Information Technology | 2,471 | 2016-11-16 | 2026-11-15 | Verified & Ingested |
| `INFY.NS` | Infosys Limited | Information Technology | 2,471 | 2016-11-16 | 2026-11-15 | Verified & Ingested |
| `HDFCBANK.NS` | HDFC Bank Limited | Financial Services | 2,471 | 2016-11-16 | 2026-11-15 | Verified & Ingested |
| `TATAMOTORS.NS` | Tata Motors Limited (via `TMPV.NS` alias) | Automotive | 2,473 | 2016-11-20 | 2026-11-19 | Verified & Ingested |
| `^NSEI` | NIFTY 50 Benchmark | Broad Market Index | 2,471 | 2016-11-16 | 2026-11-15 | Verified & Ingested |
| `^INDIAVIX` | India VIX | Market Volatility Index | 2,471 | 2016-11-16 | 2026-11-15 | Verified & Ingested |

---

## 2. Raw Market Schema & Data Types

| Field Name | Type | Unit | Description |
| :--- | :--- | :--- | :--- |
| `Date` | `datetime64[ns]` | ISO 8601 (`YYYY-MM-DD`) | Trading session calendar date (NSE trading days only). |
| `Open` | `float64` | Indian Rupees (₹) | Opening price of the session. |
| `High` | `float64` | Indian Rupees (₹) | Intraday peak price reached during the session. |
| `Low` | `float64` | Indian Rupees (₹) | Intraday trough price reached during the session. |
| `Close` | `float64` | Indian Rupees (₹) | Final unadjusted closing price of the session. |
| `Adj_Close` | `float64` | Indian Rupees (₹) | Closing price adjusted for stock splits, dividends, and rights offerings. |
| `Volume` | `int64` | Shares | Total number of equity shares traded during the session. |
| `symbol` | `string` | Ticker Symbol | NSE asset symbol identifier (e.g. `RELIANCE.NS`). |

---

## 3. Data Ingestion & Quality Validation Pipeline

Every dataset processed by `src/data/pipeline.py` undergoes five automated validation stages:

1. **Date Monotonicity & Deduplication:** Ensures records are sorted strictly chronologically. Duplicate date stamps are identified and pruned.
2. **Trailing Intraday Pruning:** When market data is queried while the exchange is live, incomplete intraday bars with missing volume or closing values are automatically removed.
3. **OHLC Boundary Verification:** Validates the physical relationships of market auctions:
   $$Low \le Open \le High \quad \text{and} \quad Low \le Close \le High$$
4. **Non-Negativity Check:** Flags and rejects any zero or negative price quotes.
5. **Missing Value Imputation:** Missing sessions (e.g. trading holidays) are not forward-filled; only valid market sessions are retained to prevent artificial volatility dampening.

---

## 4. Derived Feature Matrix (Technical Signals)

A total of 35 engineered features are computed per asset, strictly using past values ($t, t-1, \dots$):

- **Trend Features:** Simple Moving Averages (`SMA_10`, `SMA_20`, `SMA_50`, `SMA_200`), Exponential Moving Averages (`EMA_12`, `EMA_26`).
- **Momentum Features:** Relative Strength Index (`RSI_14`), Moving Average Convergence Divergence (`MACD`, `MACD_Signal`, `MACD_Hist`).
- **Volatility Features:** Bollinger Bands (`BB_Upper`, `BB_Middle`, `BB_Lower`, `BB_Width`), Average True Range (`ATR_14`), 20-day Historical Volatility.
- **Volume Indicators:** 20-day Volume SMA, Volume Ratio (`Volume / Vol_SMA_20`), On-Balance Volume (`OBV`).
- **Macro Benchmarks:** Aligned closing levels of `^NSEI` (NIFTY 50) and `^INDIAVIX`.
- **Target Variables:**
  - `target_price_1d`: Closing price at bar $t+1$.
  - `target_price_5d`: Closing price at bar $t+5$.
  - `target_price_20d`: Closing price at bar $t+20$.

---

## 5. Data Governance & Academic Ethics
- **No Lookahead Leakage:** Features at row $t$ are derived solely from information available at or before session $t$.
- **Source Transparency:** All charts and exported PDF dossiers prominently cite Yahoo Finance (`yfinance`) as the data source with exact UTC timestamps.
- **Educational Use Rights:** Data accessed through unofficial APIs is restricted to academic research, coursework evaluation, and faculty presentations.
