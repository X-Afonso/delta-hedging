"""Discrete delta hedging of a short European call."""
import numpy as np

from black_scholes import call_delta, call_price
from gbm import simulate_gbm


def delta_hedge_pnl(S0, K, T, r, sigma, mu, n_rebalance, n_paths, seed=None, sigma_hedge=None):
    """Final P&L of selling one call at the BS price and delta hedging it.

    The stock moves with volatility sigma (realized volatility). 
    The call is sold and hedged with sigma_hedge (implied volatility).

    Returns one P&L for each path, in an array (n_paths,).
    """
    if sigma_hedge is None:
        sigma_hedge = sigma
    paths = simulate_gbm(S0, T, mu, sigma, n_rebalance, n_paths, seed)
    dt = T / n_rebalance
    growth = np.exp(r * dt)


    delta = call_delta(paths[:, 0], K, T, r, sigma_hedge) # create an array of deltas for each path at time 0
    bank = call_price(S0, K, T, r, sigma_hedge) - delta * paths[:, 0] #t = 0: sell the call, buy delta shares, the rest goes to the bank (self-financing)
    
    # t_k: the bank grows one step, then we rebalance in a self-financing way
    for k in range(1, n_rebalance):
        bank = bank * growth
        new_delta = call_delta(paths[:, k], K, T - k * dt, r, sigma_hedge)
        bank = bank - (new_delta - delta) * paths[:, k]
        delta = new_delta

    # t = T: last growth step, sell the shares, pay the payoff
    S_T = paths[:, -1]
    return bank * growth + delta * S_T - np.maximum(S_T - K, 0.0)
