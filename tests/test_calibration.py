"""
Tests for calibration.py, implied_vol.py and the Treasury parser in
data_fetch.py (owner: Cal). No internet needed.

Run from the project root:   python -m pytest tests/test_calibration.py -v
"""
import sys
from math import erf, exp, log, sqrt
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import calibration as cal          # noqa: E402
from src import implied_vol as ivm          # noqa: E402
from src.data_fetch import parse_treasury_csv, _tenor_to_years  # noqa: E402


def bs_price(S, K, T, r, q, sigma, kind):
    N = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
    d1 = (log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
    d2 = d1 - sigma * sqrt(T)
    if kind == "call":
        return S * exp(-q * T) * N(d1) - K * exp(-r * T) * N(d2)
    return K * exp(-r * T) * N(-d2) - S * exp(-q * T) * N(-d1)


# ---------------------------------------------------------------- volatility
def test_historical_vol_recovers_true_sigma():
    rng = np.random.default_rng(0)
    sigma, n = 0.20, 252 * 20
    rets = rng.normal(0, sigma / np.sqrt(252), n)
    prices = pd.Series(100 * np.exp(np.cumsum(rets)))
    assert cal.historical_vol(prices) == pytest.approx(sigma, rel=0.03)


def test_rolling_and_window_vol_agree():
    rng = np.random.default_rng(1)
    prices = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500))))
    assert cal.rolling_vol(prices, 63).iloc[-1] == pytest.approx(
        cal.historical_vol(prices, window=63))


def test_constant_prices_have_zero_vol():
    assert cal.historical_vol(pd.Series([100.0] * 50)) == 0.0


# ---------------------------------------------------------------- rates
def test_par_to_continuous():
    # 4% semi-annual -> 2 ln(1.02)
    assert cal.par_to_continuous(0.04) == pytest.approx(2 * np.log(1.02))


def test_rate_interpolation_and_flat_extrapolation():
    curve = pd.DataFrame({"tenor_years": [0.25, 1.0, 2.0],
                          "r_cont": [0.04, 0.05, 0.06]})
    assert cal.rate_for_maturity(0.625, curve) == pytest.approx(0.045)
    assert cal.rate_for_maturity(0.01, curve) == pytest.approx(0.04)
    assert cal.rate_for_maturity(10.0, curve) == pytest.approx(0.06)


def test_curve_on_uses_last_available_date():
    t = pd.DataFrame({
        "Date": pd.to_datetime(["2026-11-25"] * 2 + ["2026-11-27"] * 2),
        "tenor_years": [0.25, 1.0, 0.25, 1.0],
        "yield": [0.040, 0.041, 0.050, 0.051]})
    c = cal.curve_on(t, as_of="2026-11-26")      # Thanksgiving -> 11/25
    assert c["yield"].tolist() == [0.040, 0.041]


def test_treasury_csv_parsing():
    text = ('Date,"1 Mo","1.5 Month","2 Mo","1 Yr","10 Yr"\n'
            '11/27/2026,4.10,4.08,4.05,3.90,4.20\n')
    df = parse_treasury_csv(text)
    assert set(df["tenor_years"].round(4)) == {round(1 / 12, 4), 0.125,
                                               round(2 / 12, 4), 1.0, 10.0}
    assert df.loc[df["tenor_years"] == 10.0, "yield"].iloc[0] == \
        pytest.approx(0.042)
    assert _tenor_to_years("Date") is None


# ---------------------------------------------------------------- dividends
def _divs():
    idx = pd.to_datetime(["2025-12-19", "2026-03-20", "2026-06-19",
                          "2026-09-18"])
    return pd.Series([1.8, 1.7, 1.75, 1.85], index=idx)


def test_dividend_yield():
    q = cal.dividend_yield(_divs(), spot=700.0, as_of="2026-11-30")
    assert q == pytest.approx(np.log1p(7.1 / 700.0))


def test_trailing_dividends_window():
    # 2025-12-19 drops out of a 365-day window ending 2026-12-20
    assert cal.trailing_dividends(_divs(), "2026-12-20") == pytest.approx(5.3)


def test_projected_dividends():
    proj = cal.projected_dividends(_divs(), "2026-11-30", horizon_years=0.5)
    assert proj["ex_date"].dt.month.tolist() == [12, 3]
    assert (proj["t_years"] > 0).all() and (proj["t_years"] <= 0.5).all()


def test_forward_price():
    assert cal.forward_price(100, 0.05, 0.01, 1.0) == pytest.approx(
        100 * np.exp(0.04))


# ---------------------------------------------------------------- time
def test_year_fraction():
    assert cal.year_fraction("2026-11-30", "2027-11-30") == pytest.approx(1.0)
    assert cal.year_fraction("2026-11-30", "2026-11-30") == pytest.approx(
        1 / 365)


# ---------------------------------------------------------------- chain
def test_clean_chain_filters_bad_quotes():
    chain = pd.DataFrame({
        "strike":     [600, 650, 700, 700, 1000, 700],
        "bid":        [1.0, 5.0, 10.0, 0.0, 1.0, 9.0],
        "ask":        [1.2, 5.2, 10.4, 0.5, 1.1, 9.5],
        "expiry":     ["2026-12-18"] * 5 + ["2026-12-01"],
        "option_type": ["put"] * 6,
        "openInterest": [10] * 6,
        "underlying_price": [700.0] * 6,
        "snapshot_time": ["2026-11-30T21:30:00+00:00"] * 6})
    out = cal.clean_chain(chain, as_of="2026-11-30")
    # dropped: zero bid, K/S = 1.43, 1-day expiry
    assert out["strike"].tolist() == [600, 650, 700]
    assert out["mid"].tolist() == pytest.approx([1.1, 5.1, 10.2])


# ---------------------------------------------------------------- tree & IV
def test_european_crr_matches_black_scholes():
    for kind in ("call", "put"):
        tree = ivm.crr_price(100, 105, 0.5, 0.04, 0.015, 0.2, kind,
                             steps=1000, american=False)
        assert tree == pytest.approx(bs_price(100, 105, 0.5, 0.04, 0.015,
                                              0.2, kind), abs=2e-3)


def test_american_put_worth_at_least_european():
    am = ivm.crr_price(100, 110, 1.0, 0.05, 0.0, 0.2, "put", 500)
    eu = ivm.crr_price(100, 110, 1.0, 0.05, 0.0, 0.2, "put", 500,
                       american=False)
    assert am > eu
    assert am >= 10.0                       # at least intrinsic value


def test_american_call_no_dividend_equals_european():
    am = ivm.crr_price(100, 100, 1.0, 0.05, 0.0, 0.25, "call", 400)
    eu = ivm.crr_price(100, 100, 1.0, 0.05, 0.0, 0.25, "call", 400,
                       american=False)
    assert am == pytest.approx(eu, abs=1e-10)


@pytest.mark.parametrize("kind,K,sigma", [("put", 95, 0.25), ("put", 110, 0.18),
                                          ("call", 105, 0.15),
                                          ("call", 90, 0.30)])
def test_implied_vol_round_trip(kind, K, sigma):
    S, T, r, q = 100.0, 0.4, 0.04, 0.013
    price = ivm.crr_price(S, K, T, r, q, sigma, kind, 200)
    assert ivm.implied_vol(price, S, K, T, r, q, kind, 200) == \
        pytest.approx(sigma, abs=1e-5)


def test_implied_vol_nan_below_intrinsic():
    # deep ITM put quoted below its exercise value 20 -> no solution
    assert np.isnan(ivm.implied_vol(19.0, 100, 120, 0.5, 0.04, 0.0, "put"))
    assert np.isnan(ivm.implied_vol(0.0, 100, 100, 0.5, 0.04, 0.0, "put"))


def test_implied_vol_chain_and_smile():
    S, q = 100.0, 0.01
    rate_fn = lambda T: np.full_like(np.asarray(T, float), 0.04)
    rows = []
    for kind in ("put", "call"):
        for K in (90, 95, 100, 105, 110):
            true_sig = 0.20 + 0.5 * (K / S - 1) ** 2 - 0.1 * (K / S - 1)
            px = ivm.crr_price(S, K, 0.25, 0.04, q, true_sig, kind, 150)
            rows.append(dict(strike=K, T=0.25, days=91, expiry="2027-03-01",
                             option_type=kind, mid=px, true=true_sig))
    out = ivm.implied_vol_chain(pd.DataFrame(rows), S, q, rate_fn,
                                steps=150, verbose=False)
    assert np.allclose(out["iv"], out["true"], atol=1e-5)
    smile = ivm.otm_smile(out, S)
    assert len(smile) == 5                 # puts 90,95 + calls 100,105,110
    atm = ivm.atm_iv_term_structure(out, S)
    assert atm["atm_iv"].iloc[0] == pytest.approx(0.20, abs=1e-5)


# ---------------------------------------------------------------- bloomberg
def test_parse_bloomberg_ticker():
    from src.bloomberg_import import parse_ticker
    a = parse_ticker("SPY US 12/18/26 P700 Equity")
    assert (a["expiry"], a["option_type"], a["strike"]) == ("2026-12-18", "put", 700.0)
    b = parse_ticker("SPY US 01/15/27 C762.5 Equity")
    assert (b["expiry"], b["option_type"], b["strike"]) == ("2027-01-15", "call", 762.5)


# ---------------------------------------------------------------- delta
def _bs_delta(S, K, T, r, q, sigma, kind):
    N = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
    d1 = (log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / (sigma * sqrt(T))
    return exp(-q * T) * (N(d1) if kind == "call" else N(d1) - 1)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_european_tree_delta_matches_black_scholes(kind):
    _, d = ivm.crr_price_delta(100, 100, 0.5, 0.04, 0.01, 0.2, kind, 1000,
                               american=False)
    assert d == pytest.approx(_bs_delta(100, 100, 0.5, 0.04, 0.01, 0.2, kind),
                              abs=2e-3)


def test_deep_itm_american_put_delta_is_minus_one():
    _, d = ivm.crr_price_delta(50, 100, 0.25, 0.05, 0.0, 0.2, "put", 200)
    assert d == pytest.approx(-1.0)


# ---------------------------------------------------------------- model vs market
def test_price_chain_with_own_iv_reproduces_mid():
    from src import model_vs_market as mvm
    S, q = 100.0, 0.01
    chain = pd.DataFrame({"strike": [95, 105], "T": [0.25, 0.25],
                          "option_type": ["put", "call"],
                          "expiry": ["2027-03-01"] * 2, "days": [91, 91]})
    chain["mid"] = [ivm.crr_price(S, 95, 0.25, 0.04, q, 0.22, "put", 150),
                    ivm.crr_price(S, 105, 0.25, 0.04, q, 0.17, "call", 150)]
    chain["bid"], chain["ask"] = chain["mid"] - 0.05, chain["mid"] + 0.05
    chain["spread"] = 0.10
    sig = {95: 0.22, 105: 0.17}
    out = mvm.price_chain(chain, S, q, lambda T: np.full_like(T, 0.04),
                          lambda row: sig[row.strike], steps=150)
    assert out["abs_error"].max() < 1e-9 and out["in_spread"].all()


# ---------------------------------------------------------------- hedging
def _fake_world(seed=3, n=120, sigma=0.2):
    """GBM spot path, no dividends, flat 4% rate, option quotes = tree prices
    at the true sigma, so a daily delta hedge should almost cancel."""
    from src import hedging as hd
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-01-02", periods=n)
    S = 100 * np.exp(np.cumsum(rng.normal(0, sigma / np.sqrt(252), n)))
    px = pd.DataFrame({"Close": S, "Adj Close": S}, index=dates)
    divs = pd.Series([0.0], index=[pd.Timestamp("2020-01-01")])
    tre = pd.DataFrame({"Date": [dates[0] - pd.Timedelta(days=5)] * 2,
                        "tenor_years": [0.1, 5.0], "yield": [0.0404, 0.0404]})
    state = hd.MarketState(px, divs, tre, vol_window=20)
    expiry = dates[-1] + pd.Timedelta(days=60)
    rows = []
    for d, s in zip(dates, S):
        T = (expiry - d).days / 365
        r = state.r(d, T)
        rows.append(dict(date=d, ticker="FAKE P100", expiry=expiry,
                         option_type="put", strike=100.0,
                         mid=ivm.crr_price(s, 100, T, r, 0.0, sigma, "put", 100)))
    return hd, state, pd.DataFrame(rows)


def test_delta_hedge_removes_most_risk():
    hd, state, quotes = _fake_world()
    p = hd.hedge_contract(quotes, state, sigma_mode="implied", steps=100)
    assert p["sigma"].iloc[5:].sub(0.2).abs().max() < 1e-3   # IV recovered
    hv, uv = p["hedged_daily"].var(), p["unhedged_daily"].var()
    assert 1 - hv / uv > 0.9
    assert p["hedged_pnl"].iloc[0] == 0.0


def test_hedge_respects_start_end_and_groups_by_contract():
    hd, state, quotes = _fake_world(n=60)
    q2 = quotes.assign(ticker="FAKE2")
    both = pd.concat([quotes, q2])
    d = quotes["date"]
    paths = hd.run_hedges(both, state, start=d.iloc[10], end=d.iloc[40],
                          verbose=False)
    assert set(paths["ticker"]) == {"FAKE P100", "FAKE2"}
    assert paths["date"].min() == d.iloc[10] and paths["date"].max() == d.iloc[40]
    s = hd.summarise_hedges(paths)
    assert len(s) == 2 and (s["days"] == 31).all()


def test_hedge_settles_at_expiry():
    hd, state, quotes = _fake_world(n=40)
    expiry = quotes["date"].iloc[30]
    q = quotes.assign(expiry=expiry)
    p = hd.hedge_contract(q, state, steps=50)
    last = p.iloc[-1]
    assert last["expired"] and last["date"] == expiry
    assert last["option_value"] == pytest.approx(max(100 - last["spot"], 0))


def test_bloomberg_dates_as_excel_serials():
    from src.bloomberg_import import _to_date
    out = _to_date(pd.Series([46311, pd.Timestamp("2026-09-18"), 46310.0]))
    assert out.tolist() == ["2026-10-16", "2026-09-18", "2026-10-15"]
