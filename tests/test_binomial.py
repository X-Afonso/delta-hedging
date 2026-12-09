"""Tests for the CRR binomial tree in src/binomial.py."""
import numpy as np
import pytest

from binomial import crr_price, crr_price_closed_form
from black_scholes import call_price, put_price

# Textbook example: S = K = 100, one year, r = 5%, sigma = 20%
S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20


def test_two_step_tree_by_hand():
    """N = 2 matches the hand calculation 9.5405."""
    assert crr_price(S, K, T, r, sigma, 2, "call") == pytest.approx(9.5405, abs=1e-4)

@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("N", [1, 2, 3, 10, 500])
def test_backward_induction_matches_closed_form(N, kind):
    """Both implementations give the same price."""
    a = crr_price(S, K, T, r, sigma, N, kind)
    b = crr_price_closed_form(S, K, T, r, sigma, N, kind)
    assert a == pytest.approx(b, abs=1e-10)

def test_put_call_parity_on_tree():
    """c - p = S - K e^(-rT) holds exactly for every N, not only as N grows."""
    for N in [1, 2, 7, 100]:
        c = crr_price(S, K, T, r, sigma, N, "call")
        p = crr_price(S, K, T, r, sigma, N, "put")
        assert c - p == pytest.approx(S - K * np.exp(-r * T), abs=1e-10)


def test_converges_to_black_scholes():
    """With N = 1000 the tree is within 0.01 of the Black-Scholes price."""
    bs_call = call_price(S, K, T, r, sigma)
    bs_put = put_price(S, K, T, r, sigma)
    assert crr_price(S, K, T, r, sigma, 1000, "call") == pytest.approx(bs_call, abs=0.01)
    assert crr_price(S, K, T, r, sigma, 1000, "put") == pytest.approx(bs_put, abs=0.01)

def test_invalid_kind_raises():
    """A typo in kind gives a clear error instead of a wrong number."""
    with pytest.raises(ValueError):
        crr_price(S, K, T, r, sigma, 10, "cal")