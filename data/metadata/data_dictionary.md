# StockVision AI — Dataset Card & Data Dictionary

**Last Ingestion Run:** 2026-11-17 23:38:47 UTC
**Primary Provider:** yfinance (Yahoo Finance - Unofficial)
**Exchange Focus:** National Stock Exchange of India (NSE)

## Provider Disclaimer & Terms Notice
> `yfinance` is an open-source, unofficial Yahoo Finance scraping library. It is NOT an official NSE API. The data is provided for academic, educational, and research purposes only. Review Yahoo Finance terms of service before any redistribution.

## Column Specification (`data/processed/`)
| Column Name | Data Type | Description | Basis / Notes |
|---|---|---|---|
| `Date` | String (YYYY-MM-DD) | Calendar trading session date | Chronologically sorted ascending |
| `Open` | Float64 | Opening price of the session | Raw currency units (INR) |
| `High` | Float64 | Highest traded price during session | Raw currency units (INR) |
| `Low` | Float64 | Lowest traded price during session | Raw currency units (INR) |
| `Close` | Float64 | Official closing price | Unadjusted for corporate actions |
| `Adj_Close` | Float64 | Adjusted closing price | Continuous series adjusted for dividends & splits |
| `Volume` | Int64 / Float64 | Number of shares traded | Traded volume |
| `Dividends` | Float64 | Dividend payout amount per share | Recorded on ex-dividend date |
| `Stock_Splits` | Float64 | Stock split ratio | Recorded on split execution date |
| `Symbol` | String | Ticker symbol on exchange | E.g. `RELIANCE.NS` |
| `Provider` | String | Source data adapter identifier | E.g. `yfinance` |
| `Retrieval_Timestamp` | String (ISO-8601) | Exact timestamp of download | UTC provenance tracking |

## Actual Ingested Coverage Summary
| Symbol | Status | First Date | Last Date | Row Count | Missing / Issues |
|---|---|---|---|---|---|
| `RELIANCE.NS` | **SUCCESS** | 2016-11-16 | 2026-11-15 | 2471 | Dropped 1 trailing incomplete intraday observation(s) with missing OHLC. |
| `TCS.NS` | **SUCCESS** | 2016-11-16 | 2026-11-15 | 2471 | Dropped 1 trailing incomplete intraday observation(s) with missing OHLC. |
| `INFY.NS` | **SUCCESS** | 2016-11-16 | 2026-11-15 | 2471 | Dropped 1 trailing incomplete intraday observation(s) with missing OHLC. |
| `HDFCBANK.NS` | **SUCCESS** | 2016-11-16 | 2026-11-15 | 2471 | Dropped 1 trailing incomplete intraday observation(s) with missing OHLC. |
| `TATAMOTORS.NS` | **SUCCESS** | 2016-11-20 | 2026-11-19 | 2473 | Continuous historical series sourced via TMPV.NS (Tata Motors Passenger Vehicles Limited) following NSE corporate demerger. |
| `^NSEI` | **SUCCESS** | 2016-11-16 | 2026-11-15 | 2466 | Dropped 1 trailing incomplete intraday observation(s) with missing OHLC. |
| `^BSESN` | **SUCCESS** | 2016-11-16 | 2026-11-15 | 2463 | Dropped 1 trailing incomplete intraday observation(s) with missing OHLC. |
| `^INDIAVIX` | **SUCCESS** | 2016-11-16 | 2026-11-15 | 2451 | Dropped 1 trailing incomplete intraday observation(s) with missing OHLC. |

## Transformations & Integrity Rules Applied
1. **No Lookahead Leakage:** Feature scalers and statistical indicators are fitted strictly on historical training dates in downstream phases.
2. **No Synthetic Date Filling:** Non-trading days (weekends, market holidays) are NOT filled with interpolated prices. Only actual traded exchange sessions are preserved.
3. **Dual Price Basis:** Both unadjusted `Close` and split/dividend-adjusted `Adj_Close` are preserved. Downstream modeling targets strictly use continuous `Adj_Close` to prevent artificial split price drop artifacts.
4. **Boundary Validation:** Enforced $High \ge Low$, $High \ge Open$, $High \ge Close$, $Low \le Open$, $Low \le Close$, and Non-negativity.
5. **Incomplete Row Pruning:** Any trailing incomplete intraday row containing NaNs is removed and noted in the quality report.