"""
Delta-hedging analysis (owners: Eddie + Cal).

For every option contract in a quote history (e.g. the Bloomberg file):
sell one option at the market mid on the start date, buy delta shares of
SPY, and rebalance once per trading day until the end date (or expiry).
The hedged position's value each day is the hedging P&L.

Nothing is tied to particular contracts or dates: the history is grouped by
contract (`ticker`), and start / end are arguments.

Accounting (per share of underlying; x100 for one contract):
    day 0:  cash = V0 - delta0 * S0          (premium in, shares bought)
    day t:  cash grows at r over the calendar days since the last date,
            plus delta_{t-1} * dividend if an ex-date fell in between
            P&L_t = cash + delta_{t-1} * S_t - V_t   (before rebalancing)
            then cash -= (delta_t - delta_{t-1}) * S_t
    expiry: V = intrinsic value at that day's spot, position closed.
The unhedged benchmark keeps the premium in cash and holds no shares.

Volatility used for delta (`sigma_mode`):
    'implied'     the option's own implied vol that day (from its mid);
                  falls back to the last good value
    'historical'  rolling historical vol of SPY up to that day

Simplifications: early exercise by the option holder is ignored (we mark
the short option at its market mid instead); no transaction costs.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from src import calibration as cal
from src import config
from src import implied_vol as ivm

CONTRACT_MULTIPLIER = 100


# --------------------------------------------------------------------------
# Market inputs by date
# --------------------------------------------------------------------------
class MarketState:
    """Spot, dividends, rates and historical vol for any date, from the saved
    data files (or DataFrames passed in)."""

    def __init__(self, px=None, divs=None, treasury=None, vol_window=63):
        self.px = px if px is not None else cal.load_spy_daily()
        self.divs = divs if divs is not None else cal.load_dividends()
        self.treasury = (treasury if treasury is not None
                         else cal.load_treasury())
        self.hist_vol = cal.rolling_vol(self.px["Adj Close"], vol_window)
        self._curves = {}

    def spot(self, d) -> float:
        return float(self.px["Close"].loc[:pd.Timestamp(d)].iloc[-1])

    def q(self, d) -> float:
        d = pd.Timestamp(d)
        return cal.dividend_yield(self.divs, self.spot(d), d)

    def r(self, d, T) -> float:
        d = pd.Timestamp(d)
        if d not in self._curves:
            self._curves[d] = cal.curve_on(self.treasury, d)
        return float(cal.rate_for_maturity(T, self._curves[d]))

    def sigma_hist(self, d) -> float:
        return float(self.hist_vol.loc[:pd.Timestamp(d)].iloc[-1])

    def dividends_between(self, d0, d1) -> float:
        """Cash dividend per share with ex-date in (d0, d1]."""
        d0, d1 = pd.Timestamp(d0), pd.Timestamp(d1)
        return float(self.divs[(self.divs.index > d0)
                               & (self.divs.index <= d1)].sum())


# --------------------------------------------------------------------------
# One contract
# --------------------------------------------------------------------------
def hedge_contract(quotes: pd.DataFrame, state: MarketState, start=None,
                   end=None, sigma_mode: str = "implied", steps: int = 100,
                   rebalance_every: int = 1) -> pd.DataFrame:
    """Daily delta hedge of one short option.

    quotes: rows of ONE contract with columns date, expiry, option_type,
            strike, mid (bid/ask optional). Any order.
    Returns one row per day with spot, sigma, delta, option value, positions
    and cumulative hedged / unhedged P&L (per share).
    """
    g = quotes.copy()
    g["date"] = pd.to_datetime(g["date"])
    g = g.sort_values("date")
    expiry = pd.Timestamp(g["expiry"].iloc[0])
    K = float(g["strike"].iloc[0])
    kind = g["option_type"].iloc[0]
    sign = 1.0 if kind == "call" else -1.0

    if start is not None:
        g = g[g["date"] >= pd.Timestamp(start)]
    if end is not None:
        g = g[g["date"] <= pd.Timestamp(end)]
    g = g[g["mid"].notna() & (g["mid"] > 0) | (g["date"] >= expiry)]
    if g.empty:
        return pd.DataFrame()

    rows = []
    cash = cash_u = shares = 0.0
    last_sigma = np.nan
    prev = None
    for i, row in enumerate(g.itertuples(index=False)):
        d = row.date
        S = state.spot(d)
        expired = d >= expiry
        T = cal.year_fraction(d, expiry)
        r = state.r(d, T)
        q = state.q(d)

        # ---- option value and volatility
        if expired:
            V, sigma, delta = max(sign * (S - K), 0.0), np.nan, 0.0
        else:
            V = float(row.mid)
            if sigma_mode == "implied":
                sigma = ivm.implied_vol(V, S, K, T, r, q, kind, steps)
                if not np.isfinite(sigma):
                    sigma = (last_sigma if np.isfinite(last_sigma)
                             else state.sigma_hist(d))
            elif sigma_mode == "historical":
                sigma = state.sigma_hist(d)
            else:
                raise ValueError("sigma_mode must be 'implied' or 'historical'")
            last_sigma = sigma
            new_delta = ivm.crr_price_delta(S, K, T, r, q, sigma, kind,
                                            steps)[1]
            delta = new_delta if (i % rebalance_every == 0) else shares

        # ---- carry the book forward from the previous date
        if prev is None:
            V0 = V
            cash = V0 - delta * S
            cash_u = V0
        else:
            dt = (d - prev["date"]).days / config.CALENDAR_DAYS_PER_YEAR
            cash *= np.exp(prev["r"] * dt)
            cash_u *= np.exp(prev["r"] * dt)
            cash += shares * state.dividends_between(prev["date"], d)

        hedged = cash + shares * S - V if prev is not None else 0.0
        unhedged = cash_u - V
        if prev is not None:
            cash -= (delta - shares) * S          # rebalance
        shares = delta

        rows.append({"date": d, "spot": S, "T": T, "r": r, "q": q,
                     "sigma": sigma, "delta": delta, "option_value": V,
                     "hedged_pnl": hedged, "unhedged_pnl": unhedged,
                     "expired": expired})
        prev = {"date": d, "r": r}
        if expired:
            break

    out = pd.DataFrame(rows)
    for c in ("ticker", "expiry", "option_type", "strike"):
        if c in quotes:
            out[c] = quotes[c].iloc[0]
    out["sigma_mode"] = sigma_mode
    out["hedged_daily"] = out["hedged_pnl"].diff().fillna(0.0)
    out["unhedged_daily"] = out["unhedged_pnl"].diff().fillna(0.0)
    return out


# --------------------------------------------------------------------------
# All contracts
# --------------------------------------------------------------------------
def run_hedges(history: pd.DataFrame, state: MarketState | None = None,
               start=None, end=None, sigma_mode: str = "implied",
               steps: int = 100, key: str = "ticker",
               verbose: bool = True) -> pd.DataFrame:
    """hedge_contract for every contract in `history`, grouped by `key`."""
    state = state or MarketState()
    paths = []
    groups = list(history.groupby(key))
    for n, (name, g) in enumerate(groups, 1):
        p = hedge_contract(g, state, start, end, sigma_mode, steps)
        if not p.empty:
            p[key] = name
            paths.append(p)
        if verbose:
            print(f"  [{sigma_mode}] {n}/{len(groups)} {name}")
    return pd.concat(paths, ignore_index=True) if paths else pd.DataFrame()


def summarise_hedges(paths: pd.DataFrame, key: str = "ticker",
                     multiplier: int = CONTRACT_MULTIPLIER) -> pd.DataFrame:
    """One row per contract and sigma_mode: final P&L (per contract, in $),
    daily P&L volatility hedged vs unhedged, and hedge effectiveness
    = 1 - var(hedged daily P&L) / var(unhedged daily P&L)."""
    def one(p):
        first, last = p.iloc[0], p.iloc[-1]
        hv, uv = p["hedged_daily"].iloc[1:].var(), p["unhedged_daily"].iloc[1:].var()
        return pd.Series({
            "start": first["date"].date(), "end": last["date"].date(),
            "days": len(p), "expired": bool(last["expired"]),
            "premium": first["option_value"] * multiplier,
            "final_hedged_pnl": last["hedged_pnl"] * multiplier,
            "final_unhedged_pnl": last["unhedged_pnl"] * multiplier,
            "hedged_daily_sd": np.sqrt(hv) * multiplier,
            "unhedged_daily_sd": np.sqrt(uv) * multiplier,
            "effectiveness": 1 - hv / uv if uv > 0 else np.nan,
            "avg_sigma": p["sigma"].mean(),
        })
    cols = [c for c in (key, "expiry", "option_type", "strike", "sigma_mode")
            if c in paths]
    return (paths.groupby(cols, sort=False).apply(one, include_groups=False)
            .reset_index())
