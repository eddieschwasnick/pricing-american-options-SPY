"""
Data download for the FE 620 project (owner: Cal).

Pulls everything the pricer needs from free public sources:
    - SPY daily prices          (Yahoo Finance via yfinance)
    - SPY dividend history      (Yahoo Finance via yfinance)
    - SPY option chain snapshot (Yahoo Finance via yfinance)
    - US Treasury yield curve   (home.treasury.gov, with a Yahoo fallback)

Each fetch_* function returns a pandas DataFrame and (by default) saves it
to the path defined in src/config.py.

Important: Yahoo only serves the *current* option chain, not history.
To build a history of chains (needed for hedging P&L), run
src/snapshot_chain.py once a day after the market closes.

Usage (from the project root):
    python -m src.data_fetch            # refresh prices, dividends, rates
"""
from __future__ import annotations

import io
import re
from datetime import date, datetime, timezone

import numpy as np
import pandas as pd

from src import config


# --------------------------------------------------------------------------
# Underlying prices and dividends
# --------------------------------------------------------------------------
def _ticker():
    import yfinance as yf  # imported here so the rest of src/ works without it
    return yf.Ticker(config.TICKER)


def fetch_spy_daily(start: str = "2015-01-01", end: str | None = None,
                    save: bool = True) -> pd.DataFrame:
    """Daily OHLCV for SPY. 'Close' is the raw close, 'Adj Close' is
    adjusted for dividends (use Adj Close for return/volatility work)."""
    df = _ticker().history(start=start, end=end, auto_adjust=False,
                           actions=False)
    if df.empty:
        raise RuntimeError("Yahoo returned no price data for "
                           f"{config.TICKER}. Check your internet connection.")
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "Date"
    df = df[["Open", "High", "Low", "Close", "Adj Close", "Volume"]]
    if save:
        df.to_csv(config.SPY_DAILY_CSV)
    return df


def fetch_spy_dividends(save: bool = True) -> pd.DataFrame:
    """Cash dividends per share, indexed by ex-dividend date."""
    s = _ticker().dividends
    df = s.rename("Dividend").to_frame()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.index.name = "ExDate"
    if save:
        df.to_csv(config.SPY_DIVIDENDS_CSV)
    return df


def latest_spot() -> float:
    """Most recent SPY close (or last trade during market hours)."""
    hist = _ticker().history(period="5d", auto_adjust=False)
    return float(hist["Close"].iloc[-1])


# --------------------------------------------------------------------------
# Option chain
# --------------------------------------------------------------------------
def fetch_option_chain(max_days: int | None = 365,
                       expiries: list[str] | None = None) -> pd.DataFrame:
    """Full SPY option chain (calls and puts) for every listed expiry
    up to `max_days` calendar days out (None = all expiries).

    Returns one long table with columns from Yahoo plus:
        expiry, option_type ('call'/'put'), underlying_price, snapshot_time
    """
    tk = _ticker()
    spot = latest_spot()
    now = datetime.now(timezone.utc)
    all_exp = list(tk.options)
    if expiries is None:
        expiries = all_exp
    if max_days is not None:
        today = date.today()
        expiries = [e for e in expiries
                    if (date.fromisoformat(e) - today).days <= max_days]

    frames = []
    for exp in expiries:
        chain = tk.option_chain(exp)
        for opt_type, tbl in (("call", chain.calls), ("put", chain.puts)):
            if tbl is None or tbl.empty:
                continue
            tbl = tbl.copy()
            tbl["expiry"] = exp
            tbl["option_type"] = opt_type
            frames.append(tbl)
    if not frames:
        raise RuntimeError("No option data returned by Yahoo.")

    df = pd.concat(frames, ignore_index=True)
    df["underlying_price"] = spot
    df["snapshot_time"] = now.isoformat(timespec="seconds")
    if "lastTradeDate" in df:
        df["lastTradeDate"] = pd.to_datetime(df["lastTradeDate"], utc=True)
    return df


# --------------------------------------------------------------------------
# Risk-free rates
# --------------------------------------------------------------------------
TREASURY_URL = ("https://home.treasury.gov/resource-center/data-chart-center/"
                "interest-rates/daily-treasury-rates.csv/{year}/all"
                "?type=daily_treasury_yield_curve"
                "&field_tdr_date_value={year}&page&_format=csv")


def _tenor_to_years(label: str) -> float | None:
    """'1 Mo' -> 1/12, '1.5 Month' -> 0.125, '2 Yr' -> 2.0, else None."""
    m = re.match(r"\s*([\d.]+)\s*(Mo|Month|Wk|Week|Yr|Year)", label, re.I)
    if not m:
        return None
    n, unit = float(m.group(1)), m.group(2).lower()
    if unit.startswith("w"):
        return n / 52.0
    if unit.startswith("m"):
        return n / 12.0
    return n


def parse_treasury_csv(text: str) -> pd.DataFrame:
    """Turn the Treasury's wide CSV (one column per tenor, yields in %) into
    a long table: Date, tenor_label, tenor_years, yield (decimal)."""
    wide = pd.read_csv(io.StringIO(text))
    wide["Date"] = pd.to_datetime(wide["Date"])
    long = wide.melt(id_vars="Date", var_name="tenor_label",
                     value_name="yield_pct").dropna()
    long["tenor_years"] = long["tenor_label"].map(_tenor_to_years)
    long = long.dropna(subset=["tenor_years"])
    long["yield"] = long["yield_pct"].astype(float) / 100.0
    long = long.drop(columns="yield_pct")
    return long.sort_values(["Date", "tenor_years"]).reset_index(drop=True)


def _fetch_treasury_official(years: list[int]) -> pd.DataFrame:
    import requests
    frames = []
    for y in years:
        r = requests.get(TREASURY_URL.format(year=y), timeout=30,
                         headers={"User-Agent": "Mozilla/5.0"})
        r.raise_for_status()
        frames.append(parse_treasury_csv(r.text))
    return pd.concat(frames, ignore_index=True)


def _fetch_treasury_yahoo(start: str) -> pd.DataFrame:
    """Fallback: Yahoo's Treasury yield indices (13w, 5y, 10y, 30y)."""
    import yfinance as yf
    tickers = {"^IRX": ("13 Wk", 0.25), "^FVX": ("5 Yr", 5.0),
               "^TNX": ("10 Yr", 10.0), "^TYX": ("30 Yr", 30.0)}
    frames = []
    for tkr, (label, yrs) in tickers.items():
        h = yf.Ticker(tkr).history(start=start, auto_adjust=False)
        if h.empty:
            continue
        f = pd.DataFrame({
            "Date": pd.to_datetime(h.index).tz_localize(None).normalize(),
            "tenor_label": label, "tenor_years": yrs,
            "yield": h["Close"].values / 100.0})
        frames.append(f)
    if not frames:
        raise RuntimeError("Could not download Treasury yields.")
    return pd.concat(frames, ignore_index=True).sort_values(
        ["Date", "tenor_years"]).reset_index(drop=True)


def fetch_treasury_rates(start_year: int | None = None,
                         save: bool = True) -> pd.DataFrame:
    """Daily US Treasury par yield curve (decimal yields, e.g. 0.042).
    Tries the official Treasury website first, then Yahoo."""
    this_year = date.today().year
    start_year = start_year or this_year - 1
    try:
        df = _fetch_treasury_official(list(range(start_year, this_year + 1)))
        df["source"] = "treasury.gov"
    except Exception as exc:  # network / format change -> fall back
        print(f"Treasury.gov download failed ({exc}); using Yahoo instead.")
        df = _fetch_treasury_yahoo(f"{start_year}-01-01")
        df["source"] = "yahoo"
    if save:
        df.to_csv(config.TREASURY_CSV, index=False)
    return df


# --------------------------------------------------------------------------
def refresh_all(price_start: str = "2015-01-01") -> None:
    """Refresh prices, dividends and rates (not the option chain)."""
    px = fetch_spy_daily(start=price_start)
    print(f"SPY daily: {len(px)} rows, last close {px['Close'].iloc[-1]:.2f}"
          f" on {px.index[-1].date()}  -> {config.SPY_DAILY_CSV}")
    dv = fetch_spy_dividends()
    print(f"Dividends: {len(dv)} rows -> {config.SPY_DIVIDENDS_CSV}")
    rt = fetch_treasury_rates()
    print(f"Treasury: {rt['Date'].nunique()} days "
          f"({rt['source'].iloc[0]}) -> {config.TREASURY_CSV}")


if __name__ == "__main__":
    refresh_all()
