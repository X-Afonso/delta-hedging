"""Geometric Brownian motion (GBM) price paths."""
import numpy as np


def simulate_gbm(S0, T, mu, sigma, n_steps, n_paths, seed=None):
    """Simulate GBM paths with the exact log-normal step.

    Returns an array of shape (n_paths, n_steps + 1); column 0 is S0.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    Z = rng.standard_normal((n_paths, n_steps))

    log_steps = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * Z
    log_paths = np.cumsum(log_steps, axis=1)
    log_paths = np.hstack([np.zeros((n_paths, 1)), log_paths])
    return S0 * np.exp(log_paths)
