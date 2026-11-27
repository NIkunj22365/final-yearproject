# PROMPT 10 — PHASE J: HISTORICAL BACKTESTING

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

Implement **Phase J only: a transparent historical backtesting/simulation engine**.

Build a configurable baseline strategy with explicit entry and exit rules. Signals must use only information available at that date. Use next tradable bar for execution assumptions where appropriate. Prevent look-ahead bias and survivorship bias where possible.

Include configurable assumptions for:
- brokerage
- taxes/fees
- slippage
- turnover
- execution timing

Report actual calculated:
- cumulative return
- benchmark return
- annualized return only when period length supports it
- Sharpe ratio
- maximum drawdown
- win rate
- number of trades
- transaction costs
- equity curve

Compare against buy-and-hold using the same dates and price basis. Store backtest settings and results for reproducibility. Do not repeatedly tune a strategy using the final test period. Clearly label all results as historical simulation, not expected future performance or proof of profitability.

Acceptance criteria:
- Tests cover signal timing, next-bar execution assumptions, costs, turnover, drawdown, and benchmark alignment.
- UI displays assumptions and actual calculated results.
- Stop after Phase J.
