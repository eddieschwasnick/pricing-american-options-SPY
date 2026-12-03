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
from src.binomial import crr_option_pricer


# --------------------------------------------------------------------------
# Tree Greeks
# --------------------------------------------------------------------------
def crr_greeks(S, K, T, r, q, sigma, option_type, steps=config.DEFAULT_STEPS, american=True):
    """
    Price, delta, gamma and theta of one option from a single CRR tree.

    Returns a dict: {"price": ..., "delta": ..., "gamma": ..., "theta": ...}
    """
    # call crr_option_pricer with return_layers=True (it already validates
    # option_type and steps) and pull out price, layer_1 and layer_2
    price_and_layers = crr_option_pricer(S, K, T, r, q, sigma, option_type, steps, american, return_layers=True)
    price = price_and_layers["price"]
    layer_1 = price_and_layers["layer_1"]
    layer_2 = price_and_layers["layer_2"]

    # compute dt, u, d
    # (same formulas as binomial.py). Layers use the same ordering as binomial.py:
    # index 0 = all down-moves, last index = all up-moves
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u

    # delta  - from the two nodes at step 1 (values and stock prices)
    delta = (layer_1[1] - layer_1[0]) / (S * u - S * d)

    # gamma  - from the three nodes at step 2: the change in delta between
    # the upper pair and the lower pair, per change in S
    delta_u = (layer_2[2] - layer_2[1]) / ((S * u**2)-S)
    delta_d = (layer_2[1] - layer_2[0]) / (S - (S * d**2))
    gamma = (delta_u - delta_d) / (0.5 * ((S * u**2)-(S * d**2)))

    # theta  - compare the middle node at step 2 (same stock price as today)
    #  with today's value; how much time separates them?
    theta = (layer_2[1] - price) / (2 * dt)

    greek_dict = {"price":float(price),"delta":float(delta),"gamma":float(gamma),"theta":float(theta)}

    return greek_dict


def crr_delta(S, K, T, r, q, sigma, option_type, steps=config.DEFAULT_STEPS, american=True):
    """Delta only, for the hedging code (calls crr_greeks)."""
    delta = (crr_greeks(S, K, T, r, q, sigma, option_type, steps, american))["delta"]
    return delta


# --------------------------------------------------------------------------
# Black-Scholes Greeks (European benchmark for validation)
# --------------------------------------------------------------------------
def bs_greeks(S, K, T, r, q, sigma, option_type):
    """
    Closed-form Black-Scholes delta, gamma and theta with dividend yield q.
    Same argument names as blackscholes.black_scholes.

    Returns a dict: {"delta": ..., "gamma": ..., "theta": ...}
    """
    option_type = option_type.lower()
    # Check for valid option_type
    if option_type not in ["call", "put"]:
        raise ValueError(f"Please write 'call' or 'put'. There is a possible typo. Got '{option_type}'")

    # d1, d2 (same as blackscholes.py)
    d1 = (np.log(S / K) + ((r - q + (sigma**2 / 2)) * T)) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)

    # gamma - same for call and put
    gamma = np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))

    # theta - first term (time decay of the volatility value) is shared by call and put
    decay = -S * np.exp(-q * T) * norm.pdf(d1) * sigma / (2 * np.sqrt(T))

    if option_type == "call":
        delta = np.exp(-q * T) * norm.cdf(d1)
        theta = decay + q * S * np.exp(-q * T) * norm.cdf(d1) - r * K * np.exp(-r * T) * norm.cdf(d2)
    elif option_type == "put":
        delta = np.exp(-q * T) * (norm.cdf(d1) - 1)
        theta = decay - q * S * np.exp(-q * T) * norm.cdf(-d1) + r * K * np.exp(-r * T) * norm.cdf(-d2)

    greek_dict = {"delta":float(delta),"gamma":float(gamma),"theta":float(theta)}

    return greek_dict


# --------------------------------------------------------------------------
# Quick check: python -m src.greeks
# --------------------------------------------------------------------------
if __name__ == "__main__":
    P = config.TEST_PARAMS

    # Tree European Greeks next to Black-Scholes Greeks (should agree closely at DEFAULT_STEPS)
    for option_type in ["call", "put"]:
        tree = crr_greeks(**P, option_type=option_type, american=False)
        bs = bs_greeks(**P, option_type=option_type)
        print(f"\nEuropean {option_type} ({config.DEFAULT_STEPS} steps)")
        print(f"{'':6} {'tree':>10} {'BS':>10} {'diff':>10}")
        for greek in ["delta", "gamma", "theta"]:
            print(f"{greek:6} {tree[greek]:10.4f} {bs[greek]:10.4f} {tree[greek] - bs[greek]:10.2e}")

    # Tree American Greeks for the put compared to European
    amer = crr_greeks(**P, option_type="put", american=True)
    euro = crr_greeks(**P, option_type="put", american=False)
    print(f"\nPut: American vs European tree ({config.DEFAULT_STEPS} steps)")
    print(f"{'':6} {'amer':>10} {'euro':>10} {'diff':>10}")
    for greek in ["price", "delta", "gamma", "theta"]:
        print(f"{greek:6} {amer[greek]:10.4f} {euro[greek]:10.4f} {amer[greek] - euro[greek]:10.4f}")
    print(f"theta per calendar day (amer put): {amer['theta'] / 365:.4f}")
