# StockVision AI — System Architecture & Data Flow

**Academic Engineering Reference**  
*Title: Stock Price Prediction Using Time-Series Analysis and Machine Learning*

---

## 1. High-Level System Architecture

StockVision AI is constructed as a decoupled, layered pipeline designed for maximum reproducibility, isolation, and econometric integrity:

```mermaid
graph TD
    subgraph Data Layer
        A[Yahoo Finance Adapter] -->|Raw Daily Bars| B[Data Validator]
        B -->|Cleaned OHLCV| C[Raw & Processed Data Stores]
        C -->|Feature Engineering| D[Technical Feature Matrix]
    end

    subgraph Modeling & Evaluation
        D -->|Chronological Split 70/15/15| E[Train Split]
        E -->|Train-Only Scaling| F[Model Training Hub]
        F --> G1[ARIMA]
        F --> G2[Random Forest]
        F --> G3[XGBoost]
        F --> G4[LSTM / GRU]
        G1 & G2 & G3 & G4 -->|Validation Split 15%| H[Validation MAE Selector]
        H -->|Best Model Artifacts| I[Untouched Test Audit 15%]
    end

    subgraph Analytical & Inference Services
        I --> J1[Tree SHAP Explainer]
        I --> J2[Conformal Uncertainty Predictor]
        C --> J3[Quantitative Risk Analyzer]
        C --> J4[Event-Driven Backtest Simulator]
    end

    subgraph User Experience & Reporting
        J1 & J2 & J3 & J4 --> K[Streamlit Multi-Page Studio]
        K --> L1[Interactive Web Visualizations]
        K --> L2[ReportLab PDF Dossiers]
        K --> L3[Tabular CSV Exports]
    end
```

---

## 2. Detailed Data Flow Architecture

### Sequence Diagram: Ingestion to Inference & Explanation

```mermaid
sequenceDiagram
    autonumber
    actor Analyst as User / Faculty Analyst
    participant UI as Streamlit Web Shell
    participant Pipeline as DataPipeline & Validator
    participant ModHub as Model Training & Selection
    participant XAI as TreeSHAP & Conformal Predictor
    participant PDF as ReportLab Generator

    Analyst->>UI: Selects Asset (e.g. RELIANCE.NS) & Horizon (1d)
    UI->>Pipeline: Check Cached Processed Features
    Pipeline-->>UI: Return Verified OHLCV & 35 Technical Features
    UI->>ModHub: Request Validation-Selected Model Artifact
    ModHub-->>UI: Loaded Pre-trained Weights & Scaler
    UI->>XAI: Compute Point Forecast & Conformal Interval
    XAI-->>UI: Return Point Forecast & 90% Bounds [Lower, Upper]
    UI->>XAI: Compute Tree SHAP Feature Waterfall
    XAI-->>UI: Return Additive Shapley Contributions
    Analyst->>UI: Clicks "Generate PDF Dossier"
    UI->>PDF: Compile ReportLab Document
    PDF-->>Analyst: Delivers Publication-Ready PDF File
```

---

## 3. Module Responsibilities & Folder Boundaries

| Module | Location | Primary Responsibilities |
| :--- | :--- | :--- |
| **Data Ingestion** | `src/data/pipeline.py`, `yfinance_provider.py` | Ingests market records, drops trailing intraday incomplete records, verifies ascending dates, ensures zero synthetic data. |
| **Data Validator** | `src/data/validator.py` | Validates OHLC relationships ($Low \le Open, Close \le High$), checks non-negativity, detects gaps. |
| **Feature Engineering** | `src/data/features.py` | Calculates technical signals (SMA, EMA, RSI, MACD, Bollinger Bands, ATR, OBV) without lookahead leakage. |
| **Risk Analyzer** | `src/data/risk.py` | Calculates historical volatility, 95%/99% VaR, 95% CVaR, Maximum Drawdown, Sharpe ratio, and Beta against NIFTY 50. |
| **Forecasting Models** | `src/models/` | Implementations of `ARIMA`, `RandomForest`, `XGBoost`, `LSTM`, and `GRU` inheriting from `BaseForecastModel`. |
| **Model Evaluator** | `src/models/evaluation.py` | Chronological splitting ($70/15/15$), walk-forward cross-validation, multi-metric benchmarking (MAE, RMSE, SMAPE, Dir Acc). |
| **Explainable AI** | `src/models/xai.py` | Tree SHAP explainer for compatible tree ensembles, generating global importance and local additive breakdowns. |
| **Uncertainty Engine** | `src/models/uncertainty.py` | Split Conformal Prediction engine calibrated on validation non-conformity residuals. |
| **Backtesting Engine**| `src/backtesting/engine.py` | Event-driven historical simulation with next-bar execution ($t+1$), brokerage fees, exchange charges, and slippage. |
| **Report Generator** | `src/utils/report_generator.py` | ReportLab PDF compilation and CSV data export services. |
| **Web Presentation** | `pages/`, `app.py` | Multi-page Streamlit views for exploratory, diagnostic, and faculty review sessions. |

---

## 4. Security & Privacy Safeguards
- **Zero Secret Leakage:** All API keys and environment variables are loaded strictly from `.env` via `python-dotenv`.
- **Git Protection:** `.gitignore` excludes `.env`, `artifacts/models/`, `data/raw/`, and temporary caches to prevent leaking local artifacts.
- **Input Sanitization:** Ticker symbols are strictly checked against the configured universe; file paths are sanitized to prevent directory traversal attacks.
