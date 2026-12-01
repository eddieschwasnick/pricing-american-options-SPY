'''
Calculate the BS price using Merton's extension of the Black-Scholes model 
that incorporates a continuous dividend yield.
'''

import numpy as np
from scipy.stats import norm
from src import config

def black_scholes(sigma, q, S, K, r, T, option_type):
    d1 = (np.log(S / K) + ((r - q + (sigma**2 / 2)) * T)) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    c = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    p = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    if option_type.lower() == "put":
        return p
    elif option_type.lower() == "call":
        return c
    else:
        raise ValueError(f"Please write 'call' or 'put'. There is a possible typo. Got '{option_type}'")

if __name__ == "__main__":
    # Quick check with the shared test inputs: python -m src.blackscholes
    P = config.TEST_PARAMS
    test_call = black_scholes(**P, option_type="call")
    test_put = black_scholes(**P, option_type="put")

    # Put-call parity with dividend yield: c - p = S e^(-qT) - K e^(-rT)
    lhs = test_call - test_put
    rhs = P["S"] * np.exp(-P["q"] * P["T"]) - P["K"] * np.exp(-P["r"] * P["T"])

    print(f"Call:  {test_call:.4f}")
    print(f"Put:   {test_put:.4f}")
    print(f"c - p:                  {lhs:.6f}")
    print(f"S e^(-qT) - K e^(-rT):  {rhs:.6f}")
    print("Parity holds" if np.isclose(lhs, rhs) else "Parity FAILS")

