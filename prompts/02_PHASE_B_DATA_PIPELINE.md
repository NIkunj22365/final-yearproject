# PROMPT 2 — PHASE B: REAL DATASET COLLECTION

## Rules that apply to every phase

You are building **StockVision AI**, an academic project titled **Stock Price Prediction Using Time-Series Analysis and Machine Learning**. It is an educational market analytics application, not investment advice, a broker, or a trading execution system.

Work only in the current workspace. Before editing, inspect existing files and preserve working code. Do not delete or overwrite useful work without explaining why. Implement only the phase requested in this prompt. Do not jump ahead into later phases. At the end, run the relevant tests, fix errors, and report changed files, commands run, results, limitations, and the exact next step. If blocked, explain the precise blocker and ask only for the input genuinely needed.

**Never fabricate** market prices, historical records, row counts, predictions, model metrics, news, sentiment, risk scores, backtest results, or successful operations. Never use synthetic data in the user-facing application. Synthetic data is allowed only inside clearly isolated unit tests and must never be presented as market data. If a data source, API, package, credential, or feature is unavailable, show an honest unavailable/configuration state and document it.

**Time-series integrity is mandatory:** preserve chronological order; never randomly shuffle time-series rows; use chronological train/validation/test splits; fit scalers and transformations on training data only; never use future prices, benchmark values, or news as features; avoid centered rolling windows; select models using validation data only; keep final test data untouched until final evaluation. No look-ahead leakage.

Use configuration rather than scattering ticker symbols or settings throughout the code. Keep secrets in environment variables and `.env`; commit only `.env.example`; add `.env` to `.gitignore`. Handle network failures, provider limits, missing data, and invalid inputs transparently. Cache downloads and expensive model operations so Streamlit reruns do not repeatedly download or retrain.

Use modular, maintainable Python code with type hints and useful logging where appropriate. Keep documentation synchronized with what is actually implemented. Do not claim real-time data unless the configured provider genuinely supplies it. Clearly label data as latest retrieved, end-of-day, delayed, or otherwise according to the provider.

At phase completion, provide:
1. What was implemented.
2. Files created/changed.
3. Technologies/packages used and why.
4. Exact Windows terminal commands to run or test it.
5. Test results and any remaining errors.
6. What is not implemented yet.
7. The next phase to run.

---

Implement **Phase B only: real historical market-data collection, validation, caching, and dataset documentation**.

Dataset requirements:
- Target 5–10 years of daily historical data per initial stock, to the extent the provider actually makes it available.
- Use `yfinance` as the initial educational historical-data adapter. Explicitly document that yfinance is an unofficial Yahoo Finance interface, not an official NSE API; review its terms and usage restrictions before redistribution or commercial deployment.
- Do not promise real-time data. Label the data according to what the provider actually returns.
- Build a provider abstraction so another official or licensed provider can be added later without rewriting the application.
- Download the five configured equities: RELIANCE.NS, TCS.NS, INFY.NS, HDFCBANK.NS, TATAMOTORS.NS. Attempt configured benchmarks ^NSEI, ^BSESN, ^INDIAVIX only after verifying availability. Handle unsupported symbols gracefully.
- Capture available fields: date/timestamp, Open, High, Low, Close, Adjusted Close if supplied, Volume, Dividends and Stock Splits if supplied, ticker, provider/source, and retrieval timestamp.
- Be explicit about whether downstream targets will use Close or Adjusted Close. Do not mix adjusted and unadjusted values in one target series. Retain raw OHLCV only with clear basis labels.
- Save source downloads under `data/raw/`; cleaned/normalized data under `data/processed/`; metadata and quality reports under `data/metadata/`.
- Preserve source files where practical. Do not inflate data with duplicate or synthetic rows.
- Validate schema, ticker, date order/timezone, numeric fields, duplicate dates, invalid OHLC relationships, impossible negative prices/volumes, missing values, partial downloads, and provider errors. Do not invent missing trading days or blindly fill them as traded observations.
- Add caching, manual refresh, last-updated timestamp, and clear rate-limit/network error handling.
- Create a data dictionary/dataset card documenting source, terms/licensing note, retrieval time, actual coverage dates, actual row count per ticker, missingness, transformations, and limitations. Five equities over ten years may yield roughly 12,000–13,000 rows, but this is only an estimate: never report it as actual unless measured.
- Build a Data Quality page/report showing actual results and a CSV export for collected data/quality report.

Acceptance criteria:
- A user can trigger a download and see actual retrieved records or a clear error.
- Show actual first/last dates, row counts, missing values, source, and retrieval timestamp per symbol.
- No fake or synthetic market data is displayed.
- Add tests for schema, duplicate dates, missing data, invalid tickers, and provider failure handling.
- Stop after Phase B. Do not build indicators or prediction models yet.
