'''
Greeks (delta, gamma, theta) read off the CRR binomial tree, as in Hull ch. 21.

The tree already contains everything needed: the option values at the first
two steps (the nodes right after today) give delta, gamma and theta without
repricing. Black-Scholes Greeks are included only to validate the tree
Greeks in the European case.

Units
-----
delta : change in option price per $1 change in S
gamma : change in delta per $1 change in S
theta : change in option price per YEAR of time passing
        (divide by 365 for per calendar day, matching config's day count)
'''

import numpy as np
from scipy.stats import norm

from src import config


# --------------------------------------------------------------------------
# Tree Greeks
# --------------------------------------------------------------------------
def crr_greeks(S, K, T, r, q, sigma, option_type, steps=config.DEFAULT_STEPS, american=True):
    """
    Price, delta, gamma and theta of one option from a single CRR tree.

    Returns a dict: {"price": ..., "delta": ..., "gamma": ..., "theta": ...}
    """
    # TODO: validate option_type the same way as binomial.py

    # TODO: build the same tree as crr_option_pricer (dt, u, d, discount, p_u, p_d)
    #   Note: you need the option values at step 2 (3 nodes) and step 1 (2 nodes),
    #   which crr_option_pricer throws away. Either
    #     (a) copy the backward pass here and save V when step == 2 and step == 1, or
    #     (b) add an option to binomial.py that returns those layers too
    #   (b) keeps one tree in the project; (a) is simpler to start with.

    # TODO: delta  - from the two nodes at step 1 (values and stock prices)

    # TODO: gamma  - from the three nodes at step 2: the change in delta between
    #                the upper pair and the lower pair, per change in S

    # TODO: theta  - compare the middle node at step 2 (same stock price as today)
    #                with today's value; how much time separates them?

    # TODO: return the dict
    raise NotImplementedError


def crr_delta(S, K, T, r, q, sigma, option_type, steps=config.DEFAULT_STEPS, american=True):
    """Delta only, for the hedging code (calls crr_greeks)."""
    # TODO: one line using crr_greeks
    raise NotImplementedError


# --------------------------------------------------------------------------
# Black-Scholes Greeks (European benchmark for validation)
# --------------------------------------------------------------------------
def bs_greeks(S, K, T, r, q, sigma, option_type):
    """
    Closed-form Black-Scholes delta, gamma and theta with dividend yield q.
    Same argument names as blackscholes.black_scholes.

    Returns a dict: {"delta": ..., "gamma": ..., "theta": ...}
    """
    # TODO: validate option_type
    # TODO: d1, d2 (same as blackscholes.py)
    # TODO: delta - differs for call and put; remember the e^(-qT) factor
    # TODO: gamma - same for call and put
    # TODO: theta - differs for call and put; three terms with q (Hull ch. 19)
    raise NotImplementedError


# --------------------------------------------------------------------------
# Quick check: python -m src.greeks
# --------------------------------------------------------------------------
if __name__ == "__main__":
    P = config.TEST_PARAMS
    # TODO: for call and put, print tree European Greeks next to Black-Scholes Greeks
    #   expected: they agree closely at DEFAULT_STEPS
    # TODO: print tree American Greeks for the put, and compare to European
    pass
