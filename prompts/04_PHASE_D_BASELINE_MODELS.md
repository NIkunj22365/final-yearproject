# PROMPT 4 — PHASE D: ARIMA AND TREE-BASED MODELS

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

Implement **Phase D only: baseline forecasting models**.

Create a common model interface with methods equivalent to:
- `fit(train_data, ...)`
- `predict(input_data, horizon, ...)`
- `save(path)`
- `load(path)`
- `get_metadata()`

Implement:
1. ARIMA using statsmodels. Select order using training/validation only; avoid expensive blind exhaustive searches.
2. Random Forest Regressor using scikit-learn and lagged/engineered features.
3. XGBoost Regressor using xgboost and lagged/engineered features.

Requirements:
- Start with one clear target definition and support forecast horizons of 1, 5, and 20 trading days. Do not confuse trading days with calendar days.
- Use chronological training data only. Do not randomly shuffle.
- Fit preprocessing/scalers only on training data and persist fitted transformations alongside model artifacts.
- Use deterministic seeds where practical.
- Log ticker, horizon, model/version, feature set, train date range, hyperparameters, training timestamp, software versions, artifact path, and metrics when available.
- Do not select the best model using final test results. Model selection belongs to Phase F.
- Do not invent predictions or metrics if training/data is unavailable.
- Handle per-ticker/per-horizon model failures without falsely marking them successful.

Acceptance criteria:
- Each implemented model can train, predict, save, reload, and produce finite outputs on valid input.
- Add unit tests using small clearly synthetic test fixtures only; never display those fixtures as market data.
- Stop after Phase D. LSTM/GRU come in Phase E.
