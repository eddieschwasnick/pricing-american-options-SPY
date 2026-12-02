'''
Cox-Ross-Rubinstein binomial tree as taught in class. At each node the option
is worth the larger of its exercise value and its discounted expected value from holding.
'''

import numpy as np
from src import config

def crr_option_pricer(S, K, T, r, q, sigma, option_type, steps=config.DEFAULT_STEPS, american=True, return_layers=False):
    option_type = option_type.lower()
    # Check for valid option_type
    if option_type not in ["call", "put"]:
        raise ValueError(f"Please write 'call' or 'put'. There is a possible typo. Got '{option_type}'")

    # Edge cases for when keeping return layers in Greek computation
    if steps <= 2 and return_layers==True:
        raise ValueError(f"Step count when returning layers must be at least 3. Got '{steps}'")

    # Define constants
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    discount = np.exp(-r * dt)
    p_u = (np.exp((r-q) * dt)-d) / (u-d)
    p_d = 1 - p_u

    # Check for valid p
    if not (0.0 < p_u < 1.0):
        raise ValueError(f"Risk-neutral probability p_up={p_u:.4f} outside; increase steps.")

    # Stock prices at expiry: node j has j up-moves and (steps - j) down-moves
    # Index 0 = all down-moves, last index = all up-moves
    j = np.arange(steps + 1)          # steps + 1 end nodes
    S_T = S * u**j * d**(steps - j)

    # Turn stock prices into option payoffs
    if option_type == 'call':
        V = np.maximum(S_T - K, 0)
    elif option_type == 'put':
        V = np.maximum(K - S_T, 0)

    # Backpropagation through tree from the last step before expiry back to today
    for step in range(steps - 1, -1, -1):
        # Node j's up child (one more up-move) is at j + 1 -> V[1:]; its down child is at j -> V[:-1]
        V = discount * (p_u * V[1:] + p_d * V[:-1])

        if american:
            # At each node keep the larger of holding (V) and exercising now.
            # Stock prices for this layer use the same ordering as S_T (index 0 = all down-moves, and 
            # index n = all up moves)
            j_step = np.arange(step + 1)
            S_step = S * (u ** j_step) * (d ** (step - j_step))
            exercise = (
                np.maximum(S_step - K, 0.0)
                if option_type == "call"
                else np.maximum(K - S_step, 0.0)
            )
            V = np.maximum(V, exercise)

        if return_layers:
            if step == 2:
                layer_2 = V.copy()
            elif step == 1:
                layer_1 = V.copy()

    if return_layers:
        return_dict = {"price":float(V[0]),"layer_1": layer_1,"layer_2": layer_2}
        return return_dict
    return float(V[0])
