"""Tests for hedging with the wrong volatility (implied != realized)."""
import numpy as np
import pytest

from black_scholes import call_price, gamma
from gbm import simulate_gbm
from hedging import delta_hedge_pnl

S0, K, T, r = 100.0, 100.0, 1.0, 0.05
sigma_implied = 0.20
n, n_paths = 252, 20_000


@pytest.mark.parametrize("sigma_real", [0.15, 0.25])
def test_mean_pnl_is_price_difference(sigma_real):
    """With mu = r, mean P&L = (C(implied) - C(realized)) e^(rT)."""
    pnl = delta_hedge_pnl(S0, K, T, r, sigma_real, r, n, n_paths, seed=42, sigma_hedge=sigma_implied)
    expected = (call_price(S0, K, T, r, sigma_implied) - call_price(S0, K, T, r, sigma_real)) * np.exp(r * T)
    se = pnl.std() / np.sqrt(n_paths)
    assert pnl.mean() == pytest.approx(expected, abs=4 * se)


@pytest.mark.parametrize("sigma_real", [0.15, 0.25])
def test_mean_pnl_matches_gamma_formula(sigma_real):
    """Mean P&L = E[sum of 1/2 Gamma S^2 (sigma_i^2 - sigma_r^2) e^(r(T-t)) dt] on the same paths."""
    pnl = delta_hedge_pnl(S0, K, T, r, sigma_real, r, n, n_paths, seed=42, sigma_hedge=sigma_implied)
    paths = simulate_gbm(S0, T, r, sigma_real, n, n_paths, seed=42)
    dt = T / n
    t = np.arange(n) * dt
    S = paths[:, :-1]
    g = gamma(S, K, T - t, r, sigma_implied)
    formula = (0.5 * g * S**2 * (sigma_implied**2 - sigma_real**2) * np.exp(r * (T - t)) * dt).sum(axis=1)
    se = pnl.std() / np.sqrt(n_paths)
    assert pnl.mean() == pytest.approx(formula.mean(), abs=4 * se)