"""Tests for the GBM path simulator in src/gbm.py."""
import numpy as np
import pytest

from gbm import simulate_gbm

S0, T, mu, sigma = 100.0, 1.0, 0.05, 0.20
n_steps, n_paths = 12, 100_000


@pytest.fixture(scope="module")
def paths():
    """One big set of paths, simulated once and shared by the tests below."""
    return simulate_gbm(S0, T, mu, sigma, n_steps, n_paths, seed=42)

def test_shape_and_start(paths):
    """One row per path, one column per time; every path starts at S0."""
    assert paths.shape == (n_paths, n_steps + 1)
    assert np.all(paths[:, 0] == S0)


def test_log_price_mean(paths):
    """E[ln S(T)] = ln S0 + (mu - sigma^2/2) T, within 4 standard errors."""
    x = np.log(paths[:, -1])
    theory = np.log(S0) + (mu - 0.5 * sigma**2) * T
    se = sigma * np.sqrt(T) / np.sqrt(n_paths)
    assert x.mean() == pytest.approx(theory, abs=4 * se)

@pytest.mark.parametrize("k", [6, 12])
def test_log_price_variance_grows_linearly(paths, k):
    """Var[ln S(t)] = sigma^2 t, checked at t = T/2 (k = 6) and t = T (k = 12)."""
    t = k * T / n_steps
    x = np.log(paths[:, k])
    theory = sigma**2 * t
    se = theory * np.sqrt(2 / (n_paths - 1))
    assert x.var() == pytest.approx(theory, abs=4 * se)


def test_mean_price(paths):
    """E[S(T)] = S0 e^(mu T): the -sigma^2/2 in the log drift is what makes this hold."""
    S_T = paths[:, -1]
    se = S_T.std() / np.sqrt(n_paths)
    assert S_T.mean() == pytest.approx(S0 * np.exp(mu * T), abs=4 * se)

def test_same_seed_same_paths():
    """The same seed gives the same paths; a different seed gives different ones."""
    a = simulate_gbm(S0, T, mu, sigma, n_steps, 10, seed=1)
    b = simulate_gbm(S0, T, mu, sigma, n_steps, 10, seed=1)
    c = simulate_gbm(S0, T, mu, sigma, n_steps, 10, seed=2)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)