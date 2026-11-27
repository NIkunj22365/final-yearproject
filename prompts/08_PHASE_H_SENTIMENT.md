# PROMPT 8 — PHASE H: OPTIONAL FINANCIAL NEWS SENTIMENT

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

Implement **Phase H only: an optional, provider-configured financial-news sentiment module**.

Use FinBERT or another documented financial sentiment model only after checking its model card, license, package compatibility, and runtime requirements.

Build a provider abstraction. Retrieve permitted headlines from a configured provider/API; do not scrape sources without checking their terms. If no valid provider is configured, show “Not configured” and do not invent headlines.

For each article store:
- headline
- publisher/source
- URL
- publication timestamp and timezone
- retrieval timestamp
- ticker/entity mapping
- sentiment label
- positive/neutral/negative probabilities
- sentiment model name/version

Workflow:
1. Retrieve permitted headlines.
2. Store source and timestamps.
3. Map headline to company/ticker using transparent rules.
4. Deduplicate syndicated/repeated headlines where practical.
5. Run classifier and persist probabilities.
6. Aggregate only articles published before the forecast timestamp.
7. Show actual sample headlines with links and timestamps.

Do not claim FinBERT understands every Indian-language headline. Do not treat sentiment as a buy/sell recommendation. Do not use future news as a feature. Do not fabricate news or scores.

Acceptance criteria:
- When configured, real timestamped headlines and actual classifier outputs appear.
- When not configured, the UI clearly explains what configuration is missing.
- Tests cover timestamp cutoff, deduplication, and provider-unavailable behavior.
- Stop after Phase H.
