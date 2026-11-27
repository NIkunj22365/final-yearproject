# PROMPT 1 — PHASE A: PROJECT FOUNDATION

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

Implement **Phase A only: repository setup and a minimal working application**.

Create or complete the modular project foundation:
- `app.py`, `config.py`, `requirements.txt`, `README.md`, `.env.example`, `.gitignore`.
- `pages/`, `src/`, `data/raw/`, `data/processed/`, `data/news/`, `data/metadata/`, `artifacts/models/`, `artifacts/scalers/`, `reports/`, `tests/`, and `docs/`.
- Add sensible package `__init__.py` files where needed.
- Add a professional but restrained Streamlit shell with navigation, page title, theme, empty states, and clear project disclaimer. Do not add fake market cards, prices, charts, or predictions.
- Add configuration for the initial stock universe and benchmark symbols, in one central location:
  - `RELIANCE.NS` — Reliance Industries
  - `TCS.NS` — Tata Consultancy Services
  - `INFY.NS` — Infosys
  - `HDFCBANK.NS` — HDFC Bank
  - `TATAMOTORS.NS` — Tata Motors
  - `^NSEI` — NIFTY 50
  - `^BSESN` — SENSEX
  - `^INDIAVIX` — India VIX, subject to provider verification.
- Use compatible package versions. Prefer Python 3.11 unless compatibility checks justify another version. Do not install heavy optional packages unnecessarily in this phase.
- Create a basic smoke test for imports/configuration and instructions to launch Streamlit.

Acceptance criteria:
- The app starts with the documented command.
- No fabricated financial data appears.
- Tests pass, or failures are explained precisely.
- Stop after Phase A. Do not implement data downloading or ML models yet.
