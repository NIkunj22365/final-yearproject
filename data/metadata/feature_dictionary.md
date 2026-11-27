# StockVision AI — Feature Engineering Dictionary

## Methodology & Leakage Prevention
1. **Uncentered Rolling Windows:** All moving averages, standard deviations, and indicators use strictly past bars (`center=False`).
2. **Lookahead Isolation:** Every feature computed for session $t$ strictly uses information available at or before session $t$.
3. **Dual Price Series:** Continuous indicators (returns, SMA, EMA, RSI, MACD, Bollinger Bands) use dividend/split-adjusted prices (`Adj_Close`) to prevent artificial split gap distortions.
4. **Explicit Target Definitions:** Targets for horizon $h$ ($h \in \{1, 5, 20\}$ trading days) are strictly defined as:
   - `target_price_{h}d`: Continuous adjusted closing price at $t+h$.
   - `target_return_{h}d`: Fractional price change from $t$ to $t+h$, $(P_{t+h} - P_t) / P_t$.
   - `target_direction_{h}d`: Binary classification label (1 if $target\_return_{h}d > 0$ else 0).

## Catalog of Engineered Features
| Feature Column | Category | Description | Mathematical Formula | Warm-up Bars | Leakage Safeguard |
|---|---|---|---|---|---|
| `log_return` | Returns | Daily logarithmic return of adjusted close price. | `ln(Adj_Close_t / Adj_Close_{t-1})` | 1 | Uses current and previous day adjusted close only. |
| `return_1d` | Returns | 1-day simple return. | `(Adj_Close_t - Adj_Close_{t-1}) / Adj_Close_{t-1}` | 1 | Backward-looking 1-step return. |
| `return_2d` | Returns | 2-day cumulative historical return. | `(Adj_Close_t - Adj_Close_{t-2}) / Adj_Close_{t-2}` | 2 | Backward-looking 2-step return. |
| `return_5d` | Returns | 5-day cumulative historical return (1 trading week). | `(Adj_Close_t - Adj_Close_{t-5}) / Adj_Close_{t-5}` | 5 | Backward-looking 5-step return. |
| `return_10d` | Returns | 10-day cumulative historical return (2 trading weeks). | `(Adj_Close_t - Adj_Close_{t-10}) / Adj_Close_{t-10}` | 10 | Backward-looking 10-step return. |
| `return_20d` | Returns | 20-day cumulative historical return (approx. 1 trading month). | `(Adj_Close_t - Adj_Close_{t-20}) / Adj_Close_{t-20}` | 20 | Backward-looking 20-step return. |
| `return_lag_1` | Lags | 1-day return lagged by 1 session (observed at t-1). | `return_1d_{t-1}` | 2 | Strictly past return value. |
| `return_lag_2` | Lags | 1-day return lagged by 2 sessions (observed at t-2). | `return_1d_{t-2}` | 3 | Strictly past return value. |
| `return_lag_5` | Lags | 1-day return lagged by 5 sessions. | `return_1d_{t-5}` | 6 | Strictly past return value. |
| `return_lag_10` | Lags | 1-day return lagged by 10 sessions. | `return_1d_{t-10}` | 11 | Strictly past return value. |
| `return_lag_20` | Lags | 1-day return lagged by 20 sessions. | `return_1d_{t-20}` | 21 | Strictly past return value. |
| `rolling_std_5` | Volatility | 5-day rolling standard deviation of daily returns. | `std(return_1d, window=5, center=False)` | 5 | Uncentered historical rolling window. |
| `rolling_std_20` | Volatility | 20-day rolling standard deviation of daily returns. | `std(return_1d, window=20, center=False)` | 20 | Uncentered historical rolling window. |
| `SMA_20` | Trend | 20-day Simple Moving Average. | `mean(Adj_Close, window=20, center=False)` | 20 | Uncentered backward rolling mean. |
| `SMA_50` | Trend | 50-day Simple Moving Average (intermediate trend). | `mean(Adj_Close, window=50, center=False)` | 50 | Uncentered backward rolling mean. |
| `SMA_200` | Trend | 200-day Simple Moving Average (long-term macro trend). | `mean(Adj_Close, window=200, center=False)` | 200 | Uncentered backward rolling mean. |
| `EMA_12` | Trend | 12-day Exponential Moving Average (fast MACD component). | `EMA(Adj_Close, span=12)` | 12 | Recursive filter based strictly on t <= current. |
| `EMA_20` | Trend | 20-day Exponential Moving Average. | `EMA(Adj_Close, span=20)` | 20 | Recursive filter based strictly on t <= current. |
| `EMA_26` | Trend | 26-day Exponential Moving Average (slow MACD component). | `EMA(Adj_Close, span=26)` | 26 | Recursive filter based strictly on t <= current. |
| `EMA_50` | Trend | 50-day Exponential Moving Average. | `EMA(Adj_Close, span=50)` | 50 | Recursive filter based strictly on t <= current. |
| `RSI_14` | Momentum | 14-day Relative Strength Index (Wilder's smoothing). | `100 - (100 / (1 + AvgGain_14 / AvgLoss_14))` | 14 | Calculated recursively on past price differences. |
| `MACD_line` | Momentum | Moving Average Convergence Divergence line. | `EMA_12 - EMA_26` | 26 | Difference between fast and slow historical EMAs. |
| `MACD_signal` | Momentum | MACD Signal line (9-day EMA of MACD line). | `EMA(MACD_line, span=9)` | 34 | Exponential smoothing on historical MACD line. |
| `MACD_hist` | Momentum | MACD Histogram (oscillator). | `MACD_line - MACD_signal` | 34 | Current difference between MACD line and signal. |
| `BB_upper_20` | Volatility | Bollinger Upper Band (2 standard deviations above SMA 20). | `SMA_20 + 2 * std_20` | 20 | Strictly uncentered historical distribution. |
| `BB_middle_20` | Volatility | Bollinger Middle Band (SMA 20). | `SMA_20` | 20 | Equal to SMA_20. |
| `BB_lower_20` | Volatility | Bollinger Lower Band (2 standard deviations below SMA 20). | `SMA_20 - 2 * std_20` | 20 | Strictly uncentered historical distribution. |
| `BB_bandwidth_20` | Volatility | Bollinger Bandwidth percentage spread. | `(BB_upper_20 - BB_lower_20) / BB_middle_20` | 20 | Relative width of volatility envelope. |
| `ATR_14` | Volatility | 14-day Average True Range. | `mean(max(H-L, |H-C_{t-1}|, |L-C_{t-1}|), window=14)` | 14 | Calculated using previous close and current bar range. |
| `volume_change` | Volume | 1-day percentage change in traded volume. | `(Volume_t - Volume_{t-1}) / Volume_{t-1}` | 1 | Backward-looking volume change. |
| `volume_SMA_20` | Volume | 20-day Simple Moving Average of traded volume. | `mean(Volume, window=20, center=False)` | 20 | Uncentered historical volume average. |
| `volume_std_20` | Volume | 20-day standard deviation of traded volume. | `std(Volume, window=20, center=False)` | 20 | Uncentered volume dispersion. |
| `benchmark_nifty_return` | Market Context | Daily return of NIFTY 50 (^NSEI) on aligned trading date. | `(NIFTY_t - NIFTY_{t-1}) / NIFTY_{t-1}` | 1 | Date-aligned return of broad market index at time t. |
| `benchmark_sensex_return` | Market Context | Daily return of BSE SENSEX (^BSESN) on aligned trading date. | `(SENSEX_t - SENSEX_{t-1}) / SENSEX_{t-1}` | 1 | Date-aligned return of SENSEX index at time t. |
| `benchmark_vix_change` | Market Context | Daily absolute change in India VIX (^INDIAVIX). | `VIX_t - VIX_{t-1}` | 1 | Date-aligned change in implied volatility index. |