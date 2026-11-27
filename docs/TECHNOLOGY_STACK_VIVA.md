# StockVision AI — Technology Stack & Viva Voce Guide

**Academic Reference Document for Project Viva / Faculty Defense**  
*Title: Stock Price Prediction Using Time-Series Analysis and Machine Learning*

---

## Part 1: Technology Stack Breakdown

| Technology / Library | Where Used | Why Used | Simple Explanation for Viva |
| :--- | :--- | :--- | :--- |
| **Python 3.11+ / 3.14** | Core Language | Industry standard for machine learning, scientific computing, and financial modeling. | Provides the computational backbone and extensive ecosystem for all data pipelines and machine learning algorithms. |
| **Streamlit (`>=1.35.0`)** | Presentation Layer (`app.py`, `pages/`) | Rapid, pythonic web dashboard rendering with reactive state management. | Allows building interactive, responsive analytical web dashboards in pure Python without needing complex JavaScript or front-end frameworks. |
| **pandas (`>=2.0.0`)** | Data Processing & Backtesting | High-performance tabular data structures, chronological time indexing, rolling windows. | Powers all data manipulation, date alignment, feature creation, and transaction history tracking. |
| **numpy (`>=1.25.0`)** | Math & Vectorization | Vectorized array math, statistical variance, drawdown cumulative maximums. | Provides optimized C-level matrix and numerical computations for high-speed financial analytics. |
| **scikit-learn (`>=1.4.0`)** | Baseline ML & Scaling | `RandomForestRegressor`, `StandardScaler`, cross-validation protocols. | Implements our ensemble baseline model and guarantees train-only feature normalization to prevent look-ahead bias. |
| **statsmodels (`>=0.14.0`)** | Econometric Modeling | `ARIMA` (Autoregressive Integrated Moving Average). | Serves as the classic econometric benchmark to compare linear time-series modeling against non-linear machine learning models. |
| **XGBoost (`>=2.0.0`)** | Gradient Boosted Trees | `XGBRegressor` with second-order Taylor expansion tree splitting. | Provides state-of-the-art gradient boosting performance, capturing non-linear feature interactions with regularized loss functions. |
| **SHAP (`>=0.45.0`)** | Explainable AI (`src/models/xai.py`) | Cooperative game theory (Shapley values) via `TreeExplainer`. | Computes exact additive attributions showing how each technical indicator pushes or drags the model's price forecast. |
| **scipy (`>=1.12.0`)** | Quantitative Risk Modeling | Normal distributions, quantile functions, percentile risk metrics. | Calculates parametric Value at Risk, studentized residuals, and linear regression slopes for Beta calculations. |
| **ReportLab (`>=4.0.0`)** | Academic PDF Generator | `SimpleDocTemplate`, flowable tables, PDF export engine. | Compiles publication-grade, auditable research dossiers with styled tables, metrics, and academic disclaimers into standalone PDF documents. |
| **Pytest (`>=8.0.0`)** | Quality Assurance (`tests/`) | Automated unit tests, fixtures, parameterization, and regression suites. | Ensures rigorous verification of mathematical formulas, lookahead bias prevention, and schema integrity across all modules. |
| **yfinance (`>=0.2.40`)** | Market Data Ingestion | Yahoo Finance API adapter for National Stock Exchange of India (NSE). | Downloads verified historical daily OHLCV market records across a 10-year timeline for educational analysis. |

---

## Part 2: Top Viva Questions & Answers

### Q1: What is "Look-Ahead Bias" (Data Leakage) and how did you prevent it?
**Answer:**  
Look-ahead bias occurs when future information that would not have been available at the decision time is inadvertently used to train a model or generate trading signals. In StockVision AI, we prevented look-ahead bias through three strict protocols:
1. **Chronological Splitting:** We never randomly shuffle data. Records are partitioned into $70\%$ Train, $15\%$ Validation, and $15\%$ Test strictly by historical date.
2. **Train-Only Scaling:** The `StandardScaler` is fitted *exclusively* on the training split ($\mu_{\text{train}}, \sigma_{\text{train}}$). Validation and test sets are transformed using the training parameters without re-fitting.
3. **Next-Bar ($t+1$) Execution:** In the backtesting simulation, trading signals generated at the close of bar $t$ execute strictly at the opening or close of bar $t+1$.

---

### Q2: Why did you use Split Conformal Prediction instead of simple Gaussian confidence intervals?
**Answer:**  
Standard confidence intervals assume that model forecast errors follow a Gaussian (normal) distribution. However, empirical financial returns exhibit **fat tails (leptokurtosis)** and **heteroscedasticity** (volatility clustering).  
**Conformal Prediction** is a distribution-free framework that provides finite-sample valid prediction intervals without making any parametric distributional assumptions. We calibrate non-conformity scores ($e_i = |y_i - \hat{y}_i|$) on held-out chronological validation data and compute the conformal quantile $q$. The resulting interval $[\hat{y} - q, \hat{y} + q]$ guarantees marginal coverage at the chosen nominal rate (e.g. 90%).

---

### Q3: How does Tree SHAP explain a machine learning forecast?
**Answer:**  
Tree SHAP is rooted in **cooperative game theory** (Shapley values). It evaluates the marginal contribution of each feature across all possible subsets of features. For a specific forecast, the prediction is deconstructed into:
$$\hat{y} = E[f(X)] + \sum_{j=1}^{M} \phi_j$$
Where $E[f(X)]$ is the expected baseline price, and $\phi_j$ is the additive Shapley attribution for feature $j$. Positive $\phi_j$ indicates a bullish driver pushing the forecast higher, while negative $\phi_j$ indicates a bearish drag.  
*Critical Caveat:* We emphasize that SHAP measures associative mathematical contribution within the model, not empirical economic causality.

---

### Q4: Why is Tree SHAP not used for LSTM or GRU models?
**Answer:**  
`shap.TreeExplainer` is mathematically formulated specifically for decision tree ensembles by traversing tree leaves in polynomial time $O(T L D^2)$. Recurrent neural networks (LSTM/GRU) process sequential time-series through recurrent hidden state transitions across 60 time steps. Applying Tree SHAP to neural networks would be a fundamental architectural mismatch. Neural explainability requires distinct sequence-aware frameworks (such as Integrated Gradients or Attention Rollout).

---

### Q5: What is the difference between Value-at-Risk (VaR) and Conditional Value-at-Risk (CVaR)?
**Answer:**  
- **Value at Risk (95% VaR):** Represents the threshold loss such that losses will exceed this value only 5% of the time over a 1-day horizon. However, VaR tells us nothing about *how bad* the loss will be when this threshold is breached.
- **Conditional Value-at-Risk (95% CVaR / Expected Shortfall):** The conditional expectation of loss given that the loss exceeds the 95% VaR threshold. CVaR is a **coherent risk measure** (satisfying subadditivity), quantifying the expected loss in the worst 5% tail events.

---

### Q6: How is Beta ($\beta$) calculated and what does it tell an analyst?
**Answer:**  
Beta measures an asset's systematic risk and sensitivity relative to the broad market index (NIFTY 50):
$$\beta = \frac{\text{Cov}(R_{\text{asset}}, R_{\text{market}})}{\text{Var}(R_{\text{market}})}$$
- $\beta = 1.0$: The asset moves in tandem with NIFTY 50.
- $\beta > 1.0$: The asset is more volatile and sensitive to market swings (e.g. high-beta growth stocks).
- $\beta < 1.0$: The asset exhibits defensive characteristics and lower market volatility (e.g. TCS or HDFC Bank during stable regimes).

---

### Q7: Why do you benchmark models on MAE instead of $R^2$ or Accuracy?
**Answer:**  
1. **MAE (Mean Absolute Error):** Expressed in the exact currency unit (₹ INR), making it immediately interpretable to financial analysts and faculty. Unlike RMSE, MAE does not disproportionately penalize occasional large price jumps (outliers).
2. **Directional Accuracy (%):** Measures how often the model correctly predicts the *sign* of the price movement (up or down). In trading, directional accuracy is often more valuable than raw price precision.
3. **$R^2$ Fallacy in Time-Series:** When predicting non-stationary price levels, standard $R^2$ can be misleadingly high due to autocorrelation.

---

### Q8: What transaction costs did your backtesting engine model?
**Answer:**  
Our backtest engine models three distinct real-world market frictions:
1. **Brokerage Fee:** 0.05% per trade (institutional/discount broker fee).
2. **Statutory Taxes & Exchange Charges:** 0.05% (Securities Transaction Tax [STT], GST, exchange turnover fees).
3. **Execution Slippage:** 0.05% market impact penalty (buyers execute slightly above market price; sellers execute slightly below).  
These costs ensure that simulated strategies do not claim unrealistic profits on small margin trades.
