# PROMPT 3 — PHASE C: PREPROCESSING AND FEATURE ENGINEERING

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

Implement **Phase C only: reproducible preprocessing and feature engineering** using the real datasets collected in Phase B.

Preprocessing:
- Validate schema, date order, timezone, numeric values, duplicate dates, missing values, and OHLC relationships.
- Sort chronologically and preserve source/retrieval metadata.
- Do not fabricate missing trading sessions or treat non-trading days as observations.
- Align benchmark series to stock trading dates without future leakage.
- Document adjusted/raw price basis and corporate-action considerations. Flag suspicious discontinuities.
- Ensure every transformation uses only information available at the forecast origin.

Create a reusable feature pipeline with documented columns:
- Lagged close/adjusted-close returns for 1, 2, 5, 10, and 20 trading days.
- Rolling means and standard deviations.
- SMA 20, 50, 200.
- EMA 12, 20, 26, 50.
- RSI 14.
- MACD, signal, histogram.
- Bollinger upper/lower bands and bandwidth.
- ATR.
- Volume change and rolling volume statistics.
- Daily log returns.
- Benchmark returns; sector returns if available; India VIX changes if available.
- Sentiment aggregates only in a later phase and only when timestamped data is available before the forecast time.

Use correct rolling windows and document warm-up NaNs. Never use centered rolling windows or future values to fill features. Define targets explicitly: for horizon h, state whether target is price at t+h or return from t to t+h. Do not mix target definitions.

Acceptance criteria:
- Feature tables are generated from real downloaded data.
- Include a feature dictionary explaining formula/meaning and availability.
- Add tests for indicator calculations, warm-up NaNs, date alignment, and leakage prevention.
- Stop after Phase C. Do not train models yet.
