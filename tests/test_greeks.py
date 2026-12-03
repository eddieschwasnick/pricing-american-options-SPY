'''
Tests for the tree and Black-Scholes Greeks in src/greeks.py

Run from the project root with:  pytest
'''
import numpy as np
import pytest

from src import config
from src.binomial import crr_option_pricer
from src.blackscholes import black_scholes
from src.greeks import crr_greeks, crr_delta, bs_greeks

P = config.TEST_PARAMS


# 1. Input validation
def test_bad_option_type_raises():
    with pytest.raises(ValueError):
        crr_greeks(**P, option_type="banana")
    with pytest.raises(ValueError):
        bs_greeks(**P, option_type="banana")


@pytest.mark.parametrize("steps", [1, 2])
def test_too_few_steps_raises(steps):
    # Gamma and theta need the three nodes at step 2, so steps must be at least 3
    with pytest.raises(ValueError):
        crr_greeks(**P, option_type="put", steps=steps)


# 2. Outputs agree with the pricer
@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("american", [True, False])
def test_price_matches_pricer(option_type, american):
    greeks = crr_greeks(**P, option_type=option_type, american=american)
    price = crr_option_pricer(**P, option_type=option_type, american=american)
    assert greeks["price"] == pytest.approx(price, abs=1e-12)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_crr_delta_matches_crr_greeks(option_type):
    delta = crr_delta(**P, option_type=option_type)
    greeks = crr_greeks(**P, option_type=option_type)
    assert delta == greeks["delta"]


# 3. Black-Scholes Greeks vs finite differences of black_scholes
# Checks the bs_greeks formulas against blackscholes.py, which is already tested
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_bs_greeks_match_finite_differences(option_type):
    h_S = 0.01
    h_T = 1e-5
    up = black_scholes(**{**P, "S": P["S"] + h_S}, option_type=option_type)
    mid = black_scholes(**P, option_type=option_type)
    down = black_scholes(**{**P, "S": P["S"] - h_S}, option_type=option_type)
    later = black_scholes(**{**P, "T": P["T"] - h_T}, option_type=option_type)
    earlier = black_scholes(**{**P, "T": P["T"] + h_T}, option_type=option_type)

    fd_delta = (up - down) / (2 * h_S)
    fd_gamma = (up - 2 * mid + down) / h_S**2
    # Theta is the change as time passes, i.e. as time to maturity shrinks
    fd_theta = (later - earlier) / (2 * h_T)

    bs = bs_greeks(**P, option_type=option_type)
    assert bs["delta"] == pytest.approx(fd_delta, abs=1e-6)
    assert bs["gamma"] == pytest.approx(fd_gamma, abs=1e-4)
    assert bs["theta"] == pytest.approx(fd_theta, abs=1e-4)


# 4. European tree Greeks vs Black-Scholes (python -m src.greeks)
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_european_tree_greeks_match_black_scholes(option_type):
    tree = crr_greeks(**P, option_type=option_type, american=False)
    bs = bs_greeks(**P, option_type=option_type)
    # At 500 steps delta and gamma differ by about 4e-5
    assert tree["delta"] == pytest.approx(bs["delta"], abs=1e-3)
    assert tree["gamma"] == pytest.approx(bs["gamma"], abs=1e-3)
    # Tree theta is measured over 2*dt instead of at today, so it differs by about 0.009 per year
    assert tree["theta"] == pytest.approx(bs["theta"], abs=0.05)


# 5. Put-call relationships on the European tree
def test_european_call_and_put_have_same_gamma():
    call = crr_greeks(**P, option_type="call", american=False)
    put = crr_greeks(**P, option_type="put", american=False)
    # Call minus put is linear in S (put-call parity), so its gamma is zero
    assert call["gamma"] == pytest.approx(put["gamma"], abs=1e-10)


def test_european_delta_parity():
    call = crr_greeks(**P, option_type="call", american=False)
    put = crr_greeks(**P, option_type="put", american=False)
    # From put-call parity: call delta - put delta = e^(-qT)
    assert call["delta"] - put["delta"] == pytest.approx(np.exp(-P["q"] * P["T"]), abs=1e-4)


# 6. Signs and bounds
@pytest.mark.parametrize("american", [True, False])
@pytest.mark.parametrize("K", [80.0, 100.0, 120.0])
def test_delta_and_gamma_bounds(american, K):
    params_K = {**P, "K": K}
    call = crr_greeks(**params_K, option_type="call", american=american)
    put = crr_greeks(**params_K, option_type="put", american=american)
    assert 0 <= call["delta"] <= 1
    assert -1 <= put["delta"] <= 0
    assert call["gamma"] >= 0
    assert put["gamma"] >= 0


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_at_the_money_theta_negative(option_type):
    greeks = crr_greeks(**P, option_type=option_type)
    assert greeks["theta"] < 0


# 7. Early exercise
def test_american_put_delta_more_negative_than_european():
    american = crr_greeks(**P, option_type="put", american=True)
    european = crr_greeks(**P, option_type="put", american=False)
    # python -m src.greeks: American -0.4457 vs European -0.4301
    assert american["delta"] < european["delta"]


def test_deep_itm_american_put_behaves_like_stock():
    # K far above S: both nodes at step 1 are exercised, so the put is worth K - S there,
    # which moves one-for-one with S (delta = -1, gamma = 0)
    deep_itm = {**P, "K": 150.0}
    greeks = crr_greeks(**deep_itm, option_type="put", american=True)
    assert greeks["delta"] == pytest.approx(-1.0, abs=1e-10)
    assert greeks["gamma"] == pytest.approx(0.0, abs=1e-10)
