# PROMPT 6 — PHASE F: VALIDATION, METRICS AND MODEL SELECTION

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

Implement **Phase F only: rigorous time-series evaluation, walk-forward validation, metrics, and adaptive model selection** across ARIMA, Random Forest, XGBoost, LSTM, and GRU.

Validation:
- Use chronological date-based splits. A configurable initial example is 70% train, 15% validation, 15% final test; actual boundaries must be based on dates and recorded.
- Add walk-forward/rolling-origin validation. Every fold trains only on observations before its validation window.
- Compare models on identical validation dates, ticker, and horizon.
- Select a model separately for each ticker and forecast horizon using a documented validation criterion, e.g. lowest validation MAE. RMSE and directional accuracy can be supporting metrics.
- Never tune/select on final test data. Evaluate the selected model once on the untouched final test period.
- Clearly distinguish validation metrics from test metrics in all storage and UI.

Calculate MAE, RMSE, safe MAPE (handle zero/near-zero targets), R-squared where meaningful, directional accuracy, and optional sMAPE/MASE. Explain limitations of percentage metrics and why R-squared alone is insufficient.

Create charts/reports for actual vs predicted, residuals over time, residual distribution, metric comparison, and forecast-horizon comparison.

Guard against random splitting, scaler leakage, centered rolling windows, future news/benchmark values, target leakage, and hyperparameter tuning on test data.

Persist experiment metadata and metrics in a reproducible format. Never claim one algorithm is universally best; performance varies by ticker, horizon, time window, and market regime.

Acceptance criteria:
- Tests prove chronological splitting, validation-only selection, untouched test evaluation, consistent evaluation samples, and metric correctness.
- Stop after Phase F.
