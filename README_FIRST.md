# StockVision AI — Small Sequential Antigravity Prompts

This kit divides the original StockVision AI master build specification into 12 smaller prompts. The project scope is preserved: real NSE historical data, preprocessing, technical features, five forecasting models, rigorous time-series evaluation, Streamlit UI, optional sentiment, explainability, uncertainty, risk, backtesting, reports, tests, and faculty documentation.

## How to use

1. Open your existing StockVision AI workspace in Google Antigravity.
2. Start with `prompts/00_WORKSPACE_AUDIT.md`. Paste the entire prompt into the agent.
3. Review its workspace report. Then send `prompts/01_PHASE_A_SETUP.md`.
4. Continue in order through Phase K. Paste only one prompt at a time.
5. After each phase, review the changed files and test results. Run the app/tests before moving on.
6. If the agent errors, do not paste all remaining prompts. Retry the current phase with the error details and ask it to fix only that phase.

## Important

- Do not skip the workspace audit.
- Do not ask the agent to run all phases in one message.
- Do not let it claim a dataset was downloaded unless it shows the actual downloaded files, dates, row counts, and source.
- The prompts require real historical data through yfinance as the initial adapter. yfinance is not an official NSE API. The prompts do not include a pre-downloaded dataset.
- A 5–10 year history is a target subject to provider availability, not a guaranteed coverage period.
- Keep `.env` private. Never paste API keys or passwords into chat.

## Prompt order

| File | Purpose |
|---|---|
| 00_WORKSPACE_AUDIT.md | Inspect workspace and plan |
| 01_PHASE_A_SETUP.md | Project structure and starter app |
| 02_PHASE_B_DATA_PIPELINE.md | Real historical dataset collection |
| 03_PHASE_C_FEATURES.md | Preprocessing and technical features |
| 04_PHASE_D_BASELINE_MODELS.md | ARIMA, Random Forest, XGBoost |
| 05_PHASE_E_DEEP_LEARNING.md | LSTM and GRU |
| 06_PHASE_F_EVALUATION.md | Walk-forward validation, metrics, model selection |
| 07_PHASE_G_DASHBOARD.md | Professional Streamlit pages |
| 08_PHASE_H_SENTIMENT.md | Optional timestamped financial news sentiment |
| 09_PHASE_I_XAI_UNCERTAINTY_RISK.md | SHAP, intervals, risk analysis |
| 10_PHASE_J_BACKTESTING.md | Historical strategy simulation |
| 11_PHASE_K_REPORTS_QA_SUBMISSION.md | Exports, tests, documentation, viva |

**Rule:** Antigravity must finish, test, and explain the current phase before you give it the next one.
