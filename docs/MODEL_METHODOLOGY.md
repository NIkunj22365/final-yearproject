# StockVision AI — Model Methodology & Econometric Protocol

**Academic Methodology Reference: Algorithms, Loss Functions, and Validation Controls**  
*Title: Stock Price Prediction Using Time-Series Analysis and Machine Learning*

---

## 1. Forecasting Algorithms

StockVision AI implements five distinct model families to benchmark linear econometric baselines against non-linear machine learning and deep sequential neural networks:

### 1. ARIMA (Autoregressive Integrated Moving Average)
- **Model Formulation:** $\text{ARIMA}(p, d, q)$ where $p=1, d=1, q=1$.
- **Objective:** Captures linear autocorrelation and differenced stationarity.
- **Formulation:**
  $$\Delta y_t = c + \phi_1 \Delta y_{t-1} + \theta_1 \epsilon_{t-1} + \epsilon_t$$
- **Role:** Serves as the classical linear benchmark against non-linear ML approaches.

### 2. Random Forest Regressor
- **Architecture:** Bagging ensemble of $B=100$ decorrelated decision trees with maximum depth $d=8$.
- **Formulation:**
  $$\hat{y}(x) = \frac{1}{B} \sum_{b=1}^{B} T_b(x; \Theta_b)$$
- **Role:** Mitigates overfitting through bootstrap aggregation and random feature sub-spacing; robust to outliers.

### 3. XGBoost Regressor (Extreme Gradient Boosting)
- **Architecture:** Gradient boosting of regression trees optimizing second-order Taylor expansion of the Mean Squared Error loss.
- **Regularization:** $L_1$ penalty ($\alpha$) and $L_2$ penalty ($\lambda$) to penalize leaf weights.
- **Role:** State-of-the-art tabular performance on financial features, capturing non-linear interactions.

### 4. Long Short-Term Memory (LSTM)
- **Architecture:** Recurrent neural network with memory cells and three gating mechanisms (forget gate $f_t$, input gate $i_t$, output gate $o_t$).
- **Sequence Input:** Lookback window of 60 trading days ($X \in \mathbb{R}^{60 \times d}$).
- **Role:** Overcomes the vanishing gradient problem, learning long-term temporal dependencies in volatility cycles.

### 5. Gated Recurrent Unit (GRU)
- **Architecture:** Streamlined recurrent network uniting forget and input gates into a single update gate $z_t$ and reset gate $r_t$.
- **Role:** Provides competitive sequential modeling with fewer parameters and faster training convergence than LSTM.

---

## 2. Chronological Split & Validation Protocol

Standard $k$-fold cross-validation is **invalid for time-series data** because randomly shuffling observations introduces severe look-ahead leakage. StockVision AI enforces a strict chronological three-way partition:

```
[--- Training Split: 70% ---] [--- Validation: 15% ---] [--- Untouched Test: 15% ---]
(2016-11-16 to 2023-11-09)    (2023-11-12 to 2025-05-15) (2025-05-18 to 2026-11-12)
1,729 Sessions                 370 Sessions               371 Sessions
```

### Protocol Rules:
1. **Train-Only Scaling:** `StandardScaler` is fitted exclusively on the 70% training split:
   $$\mu_{\text{train}} = \frac{1}{N_{\text{tr}}} \sum_{i=1}^{N_{\text{tr}}} x_i, \quad \sigma_{\text{train}} = \sqrt{\frac{1}{N_{\text{tr}}} \sum_{i=1}^{N_{\text{tr}}} (x_i - \mu_{\text{train}})^2}$$
   Validation and test sets are transformed using $\mu_{\text{train}}$ and $\sigma_{\text{train}}$.
2. **Validation-Only Model Selection:** The "Selected Best Model" for each asset and horizon is chosen strictly based on the lowest Validation MAE:
   $$\text{Best Model} = \arg\min_{m \in \mathcal{M}} \text{MAE}_{\text{val}}(m)$$
3. **Untouched Test Benchmark:** The test set is evaluated strictly once as an unbiased out-of-sample audit.

---

## 3. Evaluation Metrics

Model accuracy and directional effectiveness are evaluated across four complementary metrics:

1. **Mean Absolute Error (MAE):**
   $$\text{MAE} = \frac{1}{N} \sum_{i=1}^{N} |y_i - \hat{y}_i|$$
   *Directly measures average error magnitude in Indian Rupees (₹).*

2. **Root Mean Squared Error (RMSE):**
   $$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2}$$
   *Penalizes large outlier forecast errors.*

3. **Symmetric Mean Absolute Percentage Error (SMAPE):**
   $$\text{SMAPE} = \frac{100\%}{N} \sum_{i=1}^{N} \frac{|y_i - \hat{y}_i|}{(|y_i| + |\hat{y}_i|) / 2}$$
   *Scale-independent relative error bounded between 0% and 200%.*

4. **Directional Accuracy (DA %):**
   $$\text{DA} = \frac{100\%}{N-1} \sum_{i=2}^{N} \mathbb{I}\left( \text{sign}(y_i - y_{i-1}) == \text{sign}(\hat{y}_i - y_{i-1}) \right)$$
   *Measures the proportion of sessions where the predicted market movement direction matched reality.*

---

## 4. Conformal Prediction Uncertainty Methodology

To provide calibrated uncertainty intervals without assuming Gaussian errors, StockVision AI implements **Split Conformal Prediction**:

1. **Calibration:** On the chronological validation split, compute absolute residuals:
   $$R_i = |y_i - \hat{y}_i|, \quad \forall i \in \text{Val}$$
2. **Quantile Computation:** For a nominal coverage level $1 - \alpha$ (e.g. 90%, $\alpha = 0.10$):
   $$k = \left\lceil \frac{(n_{\text{val}} + 1)(1 - \alpha)}{n_{\text{val}}} \right\rceil, \quad q = R_{(k)}$$
3. **Prediction Interval:** For new test observation $x_{\text{new}}$:
   $$C(x_{\text{new}}) = [\hat{y}_{\text{new}} - q, \; \hat{y}_{\text{new}} + q]$$
4. **Empirical Validation:** Test coverage is audited against the held-out test split:
   $$\text{Test Coverage} = \frac{1}{N_{\text{test}}} \sum_{i \in \text{Test}} \mathbb{I}\left( y_i \in C(x_i) \right) \times 100\%$$
