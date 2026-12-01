"""
Daily post-close snapshot of the SPY option chain (owner: Cal).

Yahoo Finance only shows today's option prices, so we save a copy every
trading day. Over time this builds the history we need for the hedging
analysis and for comparing model vs market prices on several dates.

Run once per trading day, after 4:15pm ET, from the project root:

    python -m src.snapshot_chain

Optional flags:
    --max-days 365     only keep expiries within this many calendar days
    --no-refresh       skip refreshing prices / dividends / rates

Output: data/chains/SPY_chain_YYYY-MM-DD.csv  (one file per day)
"""
from __future__ import annotations

import argparse
from datetime import date

from src import config
from src import data_fetch


def snapshot(max_days: int | None = 365, refresh: bool = True,
             overwrite: bool = False):
    out = config.CHAINS_DIR / f"SPY_chain_{date.today().isoformat()}.csv"
    if out.exists() and not overwrite:
        print(f"{out.name} already exists - use --overwrite to replace it.")
        return out
    if refresh:
        data_fetch.refresh_all()
    chain = data_fetch.fetch_option_chain(max_days=max_days)
    chain.to_csv(out, index=False)
    n_exp = chain["expiry"].nunique()
    print(f"Saved {len(chain)} contracts across {n_exp} expiries "
          f"(spot {chain['underlying_price'].iloc[0]:.2f}) -> {out}")
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--max-days", type=int, default=365)
    p.add_argument("--no-refresh", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args()
    snapshot(max_days=a.max_days, refresh=not a.no_refresh,
             overwrite=a.overwrite)


if __name__ == "__main__":
    main()
