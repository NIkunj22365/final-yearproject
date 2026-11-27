# PROMPT 7 — PHASE G: PROFESSIONAL STREAMLIT APPLICATION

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

Implement **Phase G only: complete the core Streamlit interface**, connected to real data and the already implemented model/evaluation services.

Build these pages:
1. Overview Dashboard
2. Stock Explorer
3. Prediction Center
4. Model Lab / Model Comparison
5. Technical Analysis
6. News Intelligence placeholder (honest not-configured state until Phase H)
7. Explainable AI placeholder (honest not-yet-implemented state until Phase I)
8. Risk Analyzer placeholder (honest not-yet-implemented state until Phase I)
9. Backtesting placeholder (honest not-yet-implemented state until Phase J)
10. Reports & Data Quality

Design:
- Professional financial analytics UI, restrained dark or light theme, high contrast, consistent typography, spacing and navigation, responsive layout, useful loading/empty/error states.
- Avoid excessive gradients/decorative cards.
- No fake live ticker, fake market status, hardcoded metrics, or placeholder prices. Use “—”, “Not available”, or a clear state until real calculations exist.

Overview should show selected stock, latest retrieved price and timestamp, daily change only if valid, NIFTY/SENSEX if available, watchlist, historical chart, data freshness, and latest model run.

Stock Explorer should show real OHLCV history and available filters. Technical Analysis should show computed indicators from Phase C. Prediction Center should provide ticker selector, horizon selector (1/5/20 trading days), model or validation-based auto-select, computed forecast, actual-vs-forecast chart, interval only if implemented later, metrics, data cutoff, and educational estimate disclaimer. Model Lab should compare models using correctly labelled validation/test metrics.

Use Streamlit caching appropriately. Do not retrain on every rerun. Ensure each page handles unavailable data and failed model artifacts gracefully.

Acceptance criteria:
- Main workflows operate using real collected data and actual trained models.
- No invented UI values.
- Test core imports and run the app.
- Stop after Phase G.
