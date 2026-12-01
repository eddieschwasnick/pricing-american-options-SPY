"""
Market-parameter calibration for the FE 620 project (owner: Cal).

Turns the raw files in data/ into the inputs the binomial pricer needs:

    sigma  historical volatility of SPY        historical_vol(), rolling_vol()
    r      risk-free rate for a maturity T     rate_for_maturity()
    q      continuous dividend yield           dividend_yield()
    F      forward price for maturity T        forward_price(), forward_curve()

plus clean_chain(), which filters a raw Yahoo option chain down to
quotes that are sensible to price/calibrate against.

Conventions (shared with the rest of the project):
    - all rates and yields are decimals and continuously compounded
    - time is in years: calendar days / 365 for option maturities,
      trading days / 252 for annualising return volatility
"""
from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd

from src import config


# --------------------------------------------------------------------------
# Loading saved data
# --------------------------------------------------------------------------
def load_spy_daily() -> pd.DataFrame:
    return pd.read_csv(config.SPY_DAILY_CSV, index_col="Date",
                       parse_dates=True)


def load_dividends() -> pd.Series:
    df = pd.read_csv(config.SPY_DIVIDENDS_CSV, index_col="ExDate",
                     parse_dates=True)
    return df["Dividend"]


def load_treasury() -> pd.DataFrame:
    return pd.read_csv(config.TREASURY_CSV, parse_dates=["Date"])


def load_chain(day: str | date | None = None) -> pd.DataFrame:
    """Load a saved chain snapshot. day=None loads the most recent one."""
    files = sorted(config.CHAINS_DIR.glob("SPY_chain_*.csv"))
    if not files:
        raise FileNotFoundError(
            "No chain snapshots in data/chains/. "
            "Run `python -m src.snapshot_chain` first.")
    if day is None:
        path = files[-1]
    else:
        path = config.CHAINS_DIR / f"SPY_chain_{pd.Timestamp(day).date()}.csv"
    df = pd.read_csv(path)
    df.attrs["snapshot_date"] = path.stem.replace("SPY_chain_", "")
    return df


def available_snapshots() -> list[str]:
    return [p.stem.replace("SPY_chain_", "")
            for p in sorted(config.CHAINS_DIR.glob("SPY_chain_*.csv"))]


# --------------------------------------------------------------------------
# Time
# --------------------------------------------------------------------------
def year_fraction(as_of, expiry, min_days: float = 1.0) -> np.ndarray | float:
    """Calendar-day year fraction ACT/365 between as_of and expiry.
    Floored at `min_days` so same-day expiries don't give T = 0."""
    a = pd.to_datetime(as_of)
    e = pd.to_datetime(expiry)
    days = (e - a) / pd.Timedelta(days=1)
    days = np.maximum(np.asarray(days, dtype=float), min_days)
    out = days / config.CALENDAR_DAYS_PER_YEAR
    return float(out) if np.ndim(out) == 0 else out


# --------------------------------------------------------------------------
# Volatility
# --------------------------------------------------------------------------
def log_returns(prices: pd.Series) -> pd.Series:
    return np.log(prices / prices.shift(1)).dropna()


def historical_vol(prices: pd.Series, window: int | None = None,
                   end=None) -> float:
    """Annualised close-to-close volatility from daily prices.
    Use dividend-adjusted closes ('Adj Close') so ex-div drops
    don't look like price moves.

    window: number of trading days to use (None = whole series)
    end:    last date to include (None = latest)
    """
    p = prices.dropna()
    if end is not None:
        p = p.loc[:pd.Timestamp(end)]
    r = log_returns(p)
    if window is not None:
        r = r.iloc[-window:]
    return float(r.std(ddof=1) * np.sqrt(config.TRADING_DAYS_PER_YEAR))


def rolling_vol(prices: pd.Series, window: int = 21) -> pd.Series:
    """Rolling annualised volatility (e.g. 21d ~ 1 month, 63d ~ 3 months)."""
    r = log_returns(prices.dropna())
    return r.rolling(window).std(ddof=1) * np.sqrt(config.TRADING_DAYS_PER_YEAR)


def ewma_vol(prices: pd.Series, lam: float = 0.94) -> pd.Series:
    """RiskMetrics EWMA volatility (Hull ch. 23), annualised."""
    r = log_returns(prices.dropna())
    var = (r ** 2).ewm(alpha=1 - lam, adjust=False).mean()
    return np.sqrt(var * config.TRADING_DAYS_PER_YEAR)


def vol_summary(prices: pd.Series, end=None) -> pd.Series:
    """Historical vol over the usual look-back windows."""
    windows = {"1M (21d)": 21, "3M (63d)": 63, "6M (126d)": 126,
               "1Y (252d)": 252}
    out = {k: historical_vol(prices, w, end=end) for k, w in windows.items()}
    out["EWMA (0.94)"] = float(ewma_vol(
        prices if end is None else prices.loc[:pd.Timestamp(end)]).iloc[-1])
    return pd.Series(out, name="annualised vol")


# --------------------------------------------------------------------------
# Risk-free rate
# --------------------------------------------------------------------------
def par_to_continuous(y):
    """Treasury CMT par yields are semi-annual bond-equivalent.
    Convert to continuous compounding: r = 2 ln(1 + y/2)."""
    return 2.0 * np.log1p(np.asarray(y, dtype=float) / 2.0)


def curve_on(treasury: pd.DataFrame, as_of=None) -> pd.DataFrame:
    """Yield curve on (or the last business day before) `as_of`.
    Returns columns tenor_years, yield (par), r_cont (continuous)."""
    t = treasury.copy()
    t["Date"] = pd.to_datetime(t["Date"])
    if as_of is not None:
        t = t[t["Date"] <= pd.Timestamp(as_of)]
    if t.empty:
        raise ValueError(f"No Treasury curve on or before {as_of}.")
    d = t["Date"].max()
    c = (t[t["Date"] == d].groupby("tenor_years", as_index=False)["yield"]
         .mean().sort_values("tenor_years"))
    c["r_cont"] = par_to_continuous(c["yield"])
    c.attrs["curve_date"] = d
    return c.reset_index(drop=True)


def rate_for_maturity(T, curve: pd.DataFrame):
    """Continuously compounded risk-free rate for maturity T (years),
    linearly interpolated on the curve, flat beyond the ends."""
    return np.interp(T, curve["tenor_years"].values, curve["r_cont"].values)


# --------------------------------------------------------------------------
# Dividends and forwards
# --------------------------------------------------------------------------
def trailing_dividends(divs: pd.Series, as_of=None, days: int = 365) -> float:
    """Sum of cash dividends with ex-date in the last `days` days."""
    # default: today (NOT the last ex-date, which would shift the window back)
    as_of = (pd.Timestamp(as_of) if as_of is not None
             else pd.Timestamp.today().normalize())
    window = divs[(divs.index > as_of - pd.Timedelta(days=days))
                  & (divs.index <= as_of)]
    return float(window.sum())


def dividend_yield(divs: pd.Series, spot: float, as_of=None) -> float:
    """Continuous dividend yield from the trailing-12-month dividends:
    q = ln(1 + D_12m / S)."""
    return float(np.log1p(trailing_dividends(divs, as_of) / spot))


def projected_dividends(divs: pd.Series, as_of, horizon_years: float = 1.0
                        ) -> pd.DataFrame:
    """Expected discrete dividends over the next `horizon_years`, assuming
    each of last year's dividends repeats one year later (same amount).
    Useful if the tree models SPY's quarterly dividends discretely."""
    as_of = pd.Timestamp(as_of)
    last_year = divs[(divs.index > as_of - pd.Timedelta(days=365))
                     & (divs.index <= as_of)]
    rows = []
    for k in range(int(np.ceil(horizon_years)) + 1):
        for d, amt in last_year.items():
            ex = d + pd.DateOffset(years=k + 1)
            t = (ex - as_of).days / config.CALENDAR_DAYS_PER_YEAR
            if 0 < t <= horizon_years:
                rows.append({"ex_date": ex, "t_years": t, "amount": amt})
    return pd.DataFrame(rows, columns=["ex_date", "t_years", "amount"]
                        ).sort_values("t_years").reset_index(drop=True)


def forward_price(spot, r, q, T):
    """F(0,T) = S exp((r - q) T)  (continuous dividend yield)."""
    return spot * np.exp((np.asarray(r) - q) * np.asarray(T))


def forward_curve(spot: float, q: float, curve: pd.DataFrame,
                  maturities) -> pd.DataFrame:
    T = np.asarray(maturities, dtype=float)
    r = rate_for_maturity(T, curve)
    return pd.DataFrame({"T": T, "r": r, "q": q,
                         "forward": forward_price(spot, r, q, T)})


# --------------------------------------------------------------------------
# Option chain cleaning
# --------------------------------------------------------------------------
def clean_chain(chain: pd.DataFrame, as_of=None, spot: float | None = None,
                min_days: int = 2, max_days: int = 365,
                moneyness: tuple[float, float] = (0.7, 1.3),
                max_rel_spread: float = 0.5, min_open_interest: int = 0,
                ) -> pd.DataFrame:
    """Keep only quotes that are worth pricing / inverting.

    Adds columns: mid, spread, rel_spread, T (years), days, moneyness (K/S),
    log_moneyness ln(K/S).

    Filters:
        - two-sided market: bid > 0 and ask >= bid
        - relative bid-ask spread <= max_rel_spread
        - min_days <= days to expiry <= max_days
        - K/S inside `moneyness`
        - open interest >= min_open_interest
    """
    df = chain.copy()
    if spot is None:
        spot = float(df["underlying_price"].iloc[0])
    if as_of is None:
        as_of = (df.attrs.get("snapshot_date")
                 or pd.to_datetime(df["snapshot_time"].iloc[0]).date())
    as_of = pd.Timestamp(as_of).normalize()

    df["mid"] = 0.5 * (df["bid"] + df["ask"])
    df["spread"] = df["ask"] - df["bid"]
    df["rel_spread"] = df["spread"] / df["mid"].where(df["mid"] > 0)
    df["days"] = (pd.to_datetime(df["expiry"]) - as_of).dt.days
    df["T"] = year_fraction(as_of, df["expiry"])
    df["moneyness"] = df["strike"] / spot
    df["log_moneyness"] = np.log(df["moneyness"])

    oi = df["openInterest"].fillna(0) if "openInterest" in df else 0
    keep = ((df["bid"] > 0) & (df["ask"] >= df["bid"])
            & (df["rel_spread"] <= max_rel_spread)
            & df["days"].between(min_days, max_days)
            & df["moneyness"].between(*moneyness)
            & (oi >= min_open_interest))
    out = df[keep].reset_index(drop=True)
    out.attrs.update(chain.attrs, spot=spot, as_of=as_of)
    return out


# --------------------------------------------------------------------------
# One-stop helper
# --------------------------------------------------------------------------
def market_inputs(as_of=None, vol_window: int = 63) -> dict:
    """Everything the pricer needs for one valuation date, from saved data.
    Returns dict(spot, sigma_hist, q, curve, as_of)."""
    px = load_spy_daily()
    if as_of is None:
        as_of = px.index.max()
    as_of = pd.Timestamp(as_of)
    spot = float(px["Close"].loc[:as_of].iloc[-1])
    return {
        "as_of": as_of,
        "spot": spot,
        "sigma_hist": historical_vol(px["Adj Close"], vol_window, end=as_of),
        "q": dividend_yield(load_dividends(), spot, as_of),
        "curve": curve_on(load_treasury(), as_of),
    }
