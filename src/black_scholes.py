"""Black-Scholes prices and Greeks for European options (no dividends).

All functions take S (spot price), K (strike), T (time to maturity in years,
i.e. T - t if we are at time t), r (risk-free rate) and sigma (volatility).
"""
import numpy as np
from scipy.stats import norm

# Auxiliar functions
def phi(z): 
    """Standard normal pdf, N(0,1)."""
    return np.exp(-z**2 / 2) / np.sqrt(2 * np.pi)

def N(x):
    """Standard normal cdf"""
    # for cleaner code
    return norm.cdf(x)

def d2(S, K, T, r, sigma):
    return (np.log(S / K) + (r - 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))

def d1(S, K, T, r, sigma):
    return d2(S, K, T, r, sigma) + sigma * np.sqrt(T)

# Black_scholes functions

def call_price(S, K, T, r, sigma):
    return S*N(d1(S, K, T, r, sigma)) - K*np.exp(-r*T)*N(d2(S, K, T, r, sigma))

def put_price(S, K, T, r, sigma):
    return K*np.exp(-r*T)*N(-d2(S, K, T, r, sigma)) - S*N(-d1(S, K, T, r, sigma))

# Greeks

def call_delta(S, K, T, r, sigma):
    return N(d1(S, K, T, r, sigma))

def put_delta(S, K, T, r, sigma):
    return N(d1(S, K, T, r, sigma)) - 1

def gamma(S, K, T, r, sigma): 
    """same for calls and puts"""
    return phi(d1(S, K, T, r, sigma)) / (S * sigma * np.sqrt(T))
