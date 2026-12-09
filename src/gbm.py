"""Geometric Brownian motion (GBM) price paths."""
import numpy as np


def simulate_gbm(S0, T, mu, sigma, n_steps, n_paths, seed=None):
    """Simulate GBM paths with the exact log-normal step.

    Returns a 2D array of shape (n_paths, n_steps + 1); column 0 is S0.
    """
    # For each path, S(t+dt) = S(t) exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z), Z ~ N(0,1)

    rng = np.random.default_rng(seed)
    dt = T / n_steps
    Z_matrix = rng.standard_normal((n_paths, n_steps))

    step_exponent_matrix = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z_matrix
    exponent_matrix = np.cumsum(step_exponent_matrix, axis=1)
    full_exponent_matrix = np.hstack([np.zeros((n_paths, 1)), exponent_matrix])  # add a column of zeros for the initial price S0
    return S0 * np.exp(full_exponent_matrix)
