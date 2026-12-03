# Data dictionary (owner: Cal)

All files are created by `src/data_fetch.py` and `src/snapshot_chain.py`.
Refresh everything (and save today's option chain) from the project root,
once per trading day after 4:15pm ET:

```
python -m src.snapshot_chain
```

Yahoo Finance only shows *today's* option prices, so a missed day can't be
recovered later. Snapshots build up over time for the hedging analysis.

## `underlying/spy_daily.csv`
SPY daily prices from Yahoo Finance (2015 onward).

| column | meaning |
|---|---|
| Date | trading day |
| Open, High, Low, Close | raw prices (USD); `Close` is the spot used for pricing |
| Adj Close | close adjusted for dividends; use for returns / historical vol |
| Volume | shares traded |

## `underlying/spy_dividends.csv`
| column | meaning |
|---|---|
| ExDate | ex-dividend date |
| Dividend | cash dividend per share (USD) |

SPY pays quarterly. `calibration.dividend_yield()` turns the trailing 12
months into a continuous yield q = ln(1 + D/S).

## `rates/treasury_yield_curve.csv`
Daily US Treasury par yield curve, long format. Source: home.treasury.gov
(falls back to Yahoo's ^IRX/^FVX/^TNX/^TYX if that site is unavailable).

| column | meaning |
|---|---|
| Date | curve date |
| tenor_label | e.g. `1 Mo`, `3 Mo`, `1 Yr`, `10 Yr` |
| tenor_years | maturity in years |
| yield | par yield, decimal (0.042 = 4.2%), semi-annual bond-equivalent |
| source | `treasury.gov` or `yahoo` |

`calibration.curve_on()` converts to continuous compounding
(r = 2 ln(1 + y/2)) and `rate_for_maturity()` interpolates linearly.

## `chains/SPY_chain_YYYY-MM-DD.csv`
One file per snapshot day: every SPY call and put with expiry within 365
days. Columns from Yahoo plus four added by us.

| column | meaning |
|---|---|
| contractSymbol | OCC option symbol |
| strike | strike price K |
| lastPrice, lastTradeDate | last trade (can be stale; prefer bid/ask mid) |
| bid, ask | end-of-day quotes |
| change, percentChange | vs previous close |
| volume, openInterest | liquidity |
| impliedVolatility | Yahoo's Black-Scholes IV (European; for comparison only) |
| inTheMoney | bool |
| contractSize, currency | `REGULAR`, `USD` |
| **expiry** | expiration date (YYYY-MM-DD) |
| **option_type** | `call` or `put` |
| **underlying_price** | SPY price at snapshot time |
| **snapshot_time** | UTC timestamp of the download |

## `bloomberg/option_history.csv`
Daily bid/ask for SPY options pulled from a Bloomberg Terminal (HP export,
Hanlon Lab), all pulls combined into one table:

| pull | expiries | strikes | dates |
|---|---|---|---|
| Nov 30 2026 | Dec 18 2026, Jan 15 2027 | 700-760 | Dec 1 2025 - Nov 30 2026 |
| Dec 2 2026 | Oct 16 2026 (720-780), Nov 20 2026 (730-790) | see left | May 12 2026 - expiry |

Raw workbooks are in `bloomberg/raw/`. Rebuild the CSV with
`python -m src.bloomberg_import data/bloomberg/raw/*.xlsx`.

| column | meaning |
|---|---|
| date | trading day |
| ticker | Bloomberg security, e.g. `SPY US 12/18/26 P700 Equity` |
| expiry, option_type, strike | parsed from the ticker |
| bid, ask | Bloomberg PX_BID / PX_ASK at the close |
| mid | (bid + ask) / 2 |
| rel_spread | (ask - bid) / mid |

`bloomberg/spy_px_last.csv`: Bloomberg SPY PX_LAST, Sep 1 - Nov 30 2026 (cross-check).

## Conventions
- Rates and dividend yields: decimals, continuously compounded.
- Option maturity T: calendar days / 365. Volatility annualised with 252 trading days.
- Mid price = (bid + ask) / 2 is the market price we calibrate to.
