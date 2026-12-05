"""Tests for the Black-Scholes prices and Greeks in src/black_scholes.py."""
import numpy as np
import pytest

from black_scholes import call_price, put_price, call_delta, put_delta, gamma

# Textbook example: S = K = 100, one year, r = 5%, sigma = 20%
S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20


def test_call_price_textbook_value():
    """Call price matches the textbook value 10.4506."""
    assert call_price(S, K, T, r, sigma) == pytest.approx(10.4506, abs=1e-4)


def test_put_price_textbook_value():
    """Put price matches the textbook value 5.5735."""
    assert put_price(S, K, T, r, sigma) == pytest.approx(5.5735, abs=1e-4)


def test_put_call_parity():
    """c - p = S - K e^(-rT), for several spot prices."""
    K2, T2, r2, sigma2 = 100.0, 0.5, 0.03, 0.25
    for s in [80.0, 100.0, 120.0]:
        lhs = call_price(s, K2, T2, r2, sigma2) - put_price(s, K2, T2, r2, sigma2)
        rhs = s - K2 * np.exp(-r2 * T2)
        assert lhs == pytest.approx(rhs, abs=1e-10)


def test_delta_matches_finite_difference():
    """Delta is the slope of the price in S."""
    h = 0.01
    call_fd = (call_price(S + h, K, T, r, sigma) - call_price(S - h, K, T, r, sigma)) / (2 * h)
    put_fd = (put_price(S + h, K, T, r, sigma) - put_price(S - h, K, T, r, sigma)) / (2 * h)
    assert call_delta(S, K, T, r, sigma) == pytest.approx(call_fd, abs=1e-6)
    assert put_delta(S, K, T, r, sigma) == pytest.approx(put_fd, abs=1e-6)


def test_gamma_matches_finite_difference():
    """Gamma is the slope of delta in S (the curvature of the price)."""
    h = 0.01
    fd = (call_delta(S + h, K, T, r, sigma) - call_delta(S - h, K, T, r, sigma)) / (2 * h)
    assert gamma(S, K, T, r, sigma) == pytest.approx(fd, abs=1e-6)


def test_works_on_arrays():
    """Passing many spot prices at once gives one price per spot."""
    spots = np.array([90.0, 100.0, 110.0])
    prices = call_price(spots, K, T, r, sigma)
    assert prices.shape == (3,)
    assert prices == pytest.approx([call_price(s, K, T, r, sigma) for s in spots])