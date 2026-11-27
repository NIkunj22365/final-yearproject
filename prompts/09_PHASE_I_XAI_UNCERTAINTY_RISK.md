# PROMPT 9 — PHASE I: EXPLAINABILITY, UNCERTAINTY AND RISK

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

Implement **Phase I only: Explainable AI, prediction uncertainty, and historical risk analytics**.

Explainable AI:
- Use SHAP for compatible tree models such as Random Forest and XGBoost.
- Show global feature importance, local explanation for a selected forecast, positive/negative feature contributions, feature values, and explanation date.
- Do not claim tree SHAP explains LSTM/GRU. Only add a sequence-aware neural explanation if genuinely implemented and validated.
- Explain that feature contribution is not proof of causation.

Uncertainty:
- Add prediction intervals using a documented method such as conformal prediction with a proper chronological calibration set, or quantile regression for compatible models.
- Evaluate empirical coverage and interval width on held-out chronological data.
- Show lower bound, point forecast, upper bound, method, calibration period, and limitations.
- Never describe an interval as a guaranteed range or use “confidence” ambiguously.

Risk:
- Use historical returns and a documented benchmark.
- Calculate annualized historical volatility, historical VaR (e.g. 95%), maximum drawdown, beta versus NIFTY 50 when sufficient aligned data exists, and optional expected shortfall/CVaR.
- Document return frequency, annualization assumptions, lookback window, and VaR method.
- Label risk classifications as educational heuristics, not personalized risk advice.

Acceptance criteria:
- All displayed outputs are computed from real data and supported model artifacts.
- If data is insufficient, show unavailable with an explanation.
- Tests cover SHAP model compatibility, interval calibration/coverage, VaR, drawdown, and beta alignment.
- Stop after Phase I.
