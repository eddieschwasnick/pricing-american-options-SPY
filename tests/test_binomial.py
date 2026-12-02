'''
Tests for the CRR binomial pricer in src/binomial.py

Run from the project root with:  pytest
'''
import numpy as np
import pytest

from src import config
from src.binomial import crr_option_pricer
from src.blackscholes import black_scholes

P = config.TEST_PARAMS
P_HIGH_DIV = config.TEST_PARAMS_HIGH_DIV


# 1. Input validation
def test_bad_option_type_raises():
    with pytest.raises(ValueError):
        crr_option_pricer(**P, option_type="banana")


def test_bad_probability_raises():
    # Tiny sigma, large r, one step: e^((r-q)dt) > u, so p_u > 1
    bad_params = {**P, "sigma": 0.01, "r": 0.5, "T": 1.0}
    with pytest.raises(ValueError):
        crr_option_pricer(**bad_params, option_type="call", steps=1)


# 2. One-step tree by hand
def test_one_step_tree_matches_hand_calculation():
    S, K, T, r, q, sigma = P["S"], P["K"], P["T"], P["r"], P["q"], P["sigma"]

    # One step, so dt = T
    u = np.exp(sigma * np.sqrt(T))
    d = 1 / u
    p_u = (np.exp((r - q) * T) - d) / (u - d)

    call_up = max(S * u - K, 0)
    call_down = max(S * d - K, 0)
    hand_price = np.exp(-r * T) * (p_u * call_up + (1 - p_u) * call_down)

    tree_price = crr_option_pricer(**P, option_type="call", steps=1, american=False)
    assert tree_price == pytest.approx(hand_price, abs=1e-12)


# 3. European tree vs Black-Scholes (notebook 01, section 2)
@pytest.mark.parametrize("option_type", ["call", "put"])
def test_european_tree_matches_black_scholes(option_type):
    tree_price = crr_option_pricer(**P, option_type=option_type, american=False)
    bs_price = black_scholes(**P, option_type=option_type)
    # Notebook 02: error at 500 steps is about 0.0028, so half a cent leaves some room
    assert abs(tree_price - bs_price) < 0.005


# 4. Put-call parity on the tree (notebook 01, section 3)
def test_put_call_parity_on_tree():
    call = crr_option_pricer(**P, option_type="call", american=False)
    put = crr_option_pricer(**P, option_type="put", american=False)

    left = call - put
    right = P["S"] * np.exp(-P["q"] * P["T"]) - P["K"] * np.exp(-P["r"] * P["T"])
    # Parity holds on the tree up to rounding error
    assert left == pytest.approx(right, abs=1e-10)


# 5. American >= European (notebook 01, section 6)
@pytest.mark.parametrize("option_type", ["call", "put"])
@pytest.mark.parametrize("K", [80.0, 90.0, 100.0, 110.0, 120.0])
def test_american_at_least_european(option_type, K):
    params_K = {**P, "K": K}
    american = crr_option_pricer(**params_K, option_type=option_type, american=True)
    european = crr_option_pricer(**params_K, option_type=option_type, american=False)
    assert american >= european


# 6. Early exercise (notebook 01, sections 4 and 5)
def test_american_call_equals_european_with_low_dividend():
    american = crr_option_pricer(**P, option_type="call", american=True)
    european = crr_option_pricer(**P, option_type="call", american=False)
    assert american == pytest.approx(european, abs=1e-10)


def test_american_call_beats_european_with_high_dividend():
    american = crr_option_pricer(**P_HIGH_DIV, option_type="call", american=True)
    european = crr_option_pricer(**P_HIGH_DIV, option_type="call", american=False)
    # Notebook 01: premium is about 0.214, so 0.1 means "clearly positive", not rounding noise
    assert american - european > 0.1


def test_american_put_beats_european():
    american = crr_option_pricer(**P, option_type="put", american=True)
    european = crr_option_pricer(**P, option_type="put", american=False)
    # Notebook 01: premium is about 0.128
    assert american - european > 0.1


# 7. No-arbitrage bounds
@pytest.mark.parametrize("K", [80.0, 100.0, 120.0])
def test_american_put_at_least_intrinsic(K):
    params_K = {**P, "K": K}
    american_put = crr_option_pricer(**params_K, option_type="put", american=True)
    intrinsic = max(K - P["S"], 0)
    assert american_put >= intrinsic


def test_price_bounds():
    call = crr_option_pricer(**P, option_type="call", american=True)
    put = crr_option_pricer(**P, option_type="put", american=True)
    assert 0 <= call <= P["S"]
    assert 0 <= put <= P["K"]
