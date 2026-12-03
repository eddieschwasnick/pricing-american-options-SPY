"""
Implied volatility for American options by inverting the binomial tree


SPY options are American, so the Black-Scholes formula is not the right
model to invert. Instead we find sigma such that

    CRR_american(S, K, T, r, q, sigma) = market mid price

with Brent's root-finder.

Which tree is used
------------------
Every function takes a `pricer` argument with the signature

    pricer(S, K, T, r, q, sigma, option_type, steps) -> price

The default is the project's tree, `binomial.crr_option_pricer`, with
`config.DEFAULT_STEPS` steps, so the whole project uses one tree.

`crr_price` / `crr_price_delta` below are the original stand-in tree. They
give the same prices as `crr_option_pricer` (checked to ~1e-12). Hedging
now reads delta from `greeks.crr_delta`; these are kept only because
tests/test_calibration.py still checks them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src import config
from src.binomial import crr_option_pricer

SIGMA_LO, SIGMA_HI = 1e-3, 5.0


# --------------------------------------------------------------------------
# Stand-in CRR pricer (legacy; see module docstring)
# --------------------------------------------------------------------------
def crr_price(S, K, T, r, q, sigma, option_type="put", steps=200,
              american=True):
    """Cox-Ross-Rubinstein binomial price with continuous dividend yield q.
    option_type: 'call' or 'put'."""
    return crr_price_delta(S, K, T, r, q, sigma, option_type, steps,
                           american)[0]


def crr_price_delta(S, K, T, r, q, sigma, option_type="put", steps=200,
                    american=True):
    """CRR price and delta. Delta is read off the tree's first step:
    (V_up - V_down) / (S_up - S_down)  (Hull ch. 21)."""
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    disc = np.exp(-r * dt)
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0.0 < p < 1.0:
        raise ValueError(f"Risk-neutral probability {p:.4f} outside (0,1); "
                         "increase steps.")
    sign = 1.0 if option_type == "call" else -1.0

    j = np.arange(steps + 1)
    ST = S * u ** (steps - 2 * j)           # j = number of down moves
    V = np.maximum(sign * (ST - K), 0.0)
    delta = np.nan
    for n in range(steps - 1, -1, -1):
        V = disc * (p * V[:-1] + (1 - p) * V[1:])
        if american:
            Sn = S * u ** (n - 2 * np.arange(n + 1))
            V = np.maximum(V, sign * (Sn - K))
        if n == 1:                       # nodes S*u and S*d
            delta = (V[0] - V[1]) / (S * u - S * d)
    if steps == 1:
        ST1 = np.array([S * u, S * d])
        V1 = np.maximum(sign * (ST1 - K), 0.0)
        delta = (V1[0] - V1[1]) / (S * u - S * d)
    return float(V[0]), float(delta)


# --------------------------------------------------------------------------
# Inversion
# --------------------------------------------------------------------------
def implied_vol(price, S, K, T, r, q, option_type="put",
                steps=config.DEFAULT_STEPS, pricer=crr_option_pricer,
                tol=1e-6) -> float:
    """Implied vol of one American option. Returns NaN if no sigma in
    [SIGMA_LO, SIGMA_HI] reproduces the price (e.g. price below intrinsic
    value, or a stale quote)."""
    if not np.isfinite(price) or price <= 0 or T <= 0:
        return np.nan

    def f(sig):
        return pricer(S, K, T, r, q, sig, option_type, steps) - price

    # A CRR tree needs sigma*sqrt(dt) > |r-q|*dt (else p is outside (0,1)),
    # so the smallest usable sigma depends on r, q and the step size.
    lo = max(SIGMA_LO, 1.05 * abs(r - q) * np.sqrt(T / steps) + 1e-4)
    f_lo, f_hi = f(lo), f(SIGMA_HI)
    if f_lo > 0 or f_hi < 0:      # price outside the model's range
        return np.nan
    if f_lo == 0:
        return lo
    return float(brentq(f, lo, SIGMA_HI, xtol=tol, maxiter=100))


def implied_vol_chain(chain: pd.DataFrame, spot: float, q: float,
                      rate_fn, steps: int = config.DEFAULT_STEPS,
                      price_col: str = "mid", pricer=crr_option_pricer,
                      verbose: bool = True) -> pd.DataFrame:
    """Add an 'iv' column (and 'r') to a cleaned chain.

    chain:   output of calibration.clean_chain (needs strike, T,
             option_type and `price_col`)
    rate_fn: function T -> continuous risk-free rate, e.g.
             lambda T: calibration.rate_for_maturity(T, curve)
    """
    df = chain.copy()
    df["r"] = rate_fn(df["T"].values)
    ivs = np.empty(len(df))
    for i, row in enumerate(df.itertuples(index=False)):
        ivs[i] = implied_vol(getattr(row, price_col), spot, row.strike,
                             row.T, row.r, q, row.option_type, steps, pricer)
        if verbose and (i + 1) % 250 == 0:
            print(f"  {i + 1}/{len(df)} options inverted")
    df["iv"] = ivs
    if verbose:
        print(f"Implied vol found for {np.isfinite(ivs).sum()} of {len(df)} "
              "quotes.")
    return df


def atm_iv_term_structure(iv_chain: pd.DataFrame, spot: float,
                          band: float = 0.02) -> pd.DataFrame:
    """At-the-money implied vol per expiry: average IV of quotes with
    |K/S - 1| <= band, using OTM options (puts below spot, calls above)."""
    d = iv_chain.dropna(subset=["iv"])
    otm = (((d["option_type"] == "put") & (d["strike"] <= spot))
           | ((d["option_type"] == "call") & (d["strike"] >= spot)))
    d = d[otm & ((d["strike"] / spot - 1).abs() <= band)]
    return (d.groupby(["expiry", "days", "T"], as_index=False)["iv"].mean()
            .rename(columns={"iv": "atm_iv"}).sort_values("T")
            .reset_index(drop=True))


def otm_smile(iv_chain: pd.DataFrame, spot: float) -> pd.DataFrame:
    """One IV per (expiry, strike): OTM puts below spot, OTM calls above.
    OTM quotes are the most liquid and least affected by early exercise."""
    d = iv_chain.dropna(subset=["iv"])
    otm = (((d["option_type"] == "put") & (d["strike"] < spot))
           | ((d["option_type"] == "call") & (d["strike"] >= spot)))
    return d[otm].sort_values(["T", "strike"]).reset_index(drop=True)
