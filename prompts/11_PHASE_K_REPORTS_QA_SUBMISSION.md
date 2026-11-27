# PROMPT 11 — PHASE K: REPORTS, FINAL QA AND FACULTY DOCUMENTATION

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

Implement **Phase K only: exports, full quality assurance, and final academic submission documentation**.

Exports:
- Generate PDF reports using ReportLab and CSV exports for available real datasets, predictions, metrics, risk analysis, and backtest results.
- Include generation timestamp, ticker, horizon, model/version, data cutoff, data source, assumptions, and limitations where relevant.
- Never fill missing results with invented values.

Create/update these accurate documents:
1. `README.md` — setup, run, features, screenshots placeholders, limitations.
2. `docs/PROJECT_DOCUMENTATION.md` — abstract, problem statement, objectives, scope, background, methodology, architecture, modules, results, limitations, future scope, conclusion.
3. `docs/TECHNOLOGY_STACK_VIVA.md` — every technology, why used, where used, simple explanation, likely viva questions and answers.
4. `docs/SYSTEM_ARCHITECTURE.md` — architecture, data flow, module responsibilities, Mermaid diagrams.
5. `docs/DATASET_DOCUMENTATION.md` — sources, fields, actual date ranges, actual row counts, quality report, terms, transformations, limitations.
6. `docs/MODEL_METHODOLOGY.md` — algorithms, target definition, features, split strategy, metrics, selection, leakage controls.
7. `docs/USER_MANUAL.md` — how to run and use every page.
8. `docs/LIMITATIONS_AND_ETHICS.md` — uncertainty, data rights, no investment advice, backtesting caveats.

Run the complete Pytest suite and smoke test. Add/verify tests for ticker validation, schema, duplicates/missing dates, feature calculations, leakage, chronological split, train-only scaler fit, model output shapes/finite values, metrics, model selection, VaR/drawdown, backtest costs, SQLite persistence, and report generation. Use synthetic fixtures only inside isolated tests.

Verify:
- app launches from documented commands;
- real historical data can be fetched or loaded from documented local files;
- source and freshness are visible;
- all five required models are implemented or any genuine limitation is documented;
- chronological validation and untouched test evaluation are enforced;
- predictions, risk and backtest outputs are computed, not hardcoded;
- sentiment is real or explicitly unavailable;
- SHAP is only used for supported models;
- remaining failures and limitations are documented honestly.

Do not invent experiment results in documentation. Populate results tables only from saved actual experiment outputs; otherwise mark them “Pending experiment”.

At the end, provide a final checklist, exact run commands, known limitations, and a concise explanation the student can use in a faculty demonstration/viva.
