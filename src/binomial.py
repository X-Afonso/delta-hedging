"""Cox-Ross-Rubinstein (CRR) binomial tree for European options."""
import numpy as np
from scipy.stats import binom

def crr_setup(S, K, T, r, sigma, N, kind):
    """Outputs (risk-neutral up probability, payoff at maturity for each final node as an (N+1)-array)"""
    dt = T/N
    u = np.exp(sigma*np.sqrt(dt))
    d = 1/u
    q = (np.exp(r*dt)-d)/(u-d)
    j = np.arange(0,N+1) #N steps means N+1 nodes at maturity. j is number of down moves
    if kind=="call":
        payoff = np.maximum(0,S*u**(N-j)*d**j-K)
    elif kind=="put":
        payoff = np.maximum(0,K-S*u**(N-j)*d**j)
    else:
        raise ValueError("kind must be 'call' or 'put'")
    return q,payoff

def crr_price(S, K, T, r, sigma, N, kind):
    """European option price on an N-step CRR tree, by backward induction."""
    q,V = crr_setup(S, K, T, r, sigma, N, kind)
    dt = T/N
    disc = np.exp(-r*dt)
    for _ in range(N):
        V = disc*(q*V[:-1]+(1-q)*V[1:])
    return V[0]

def crr_price_closed_form(S, K, T, r, sigma, N, kind):
    """European option price on an N-step CRR tree, by closed-form formula."""
    q, payoff = crr_setup(S, K, T, r, sigma, N, kind)
    j = np.arange(N + 1)
    weights = binom.pmf(j, N, 1-q)  # C(N, j) (1-q)^j q^(N-j), computed in log space
    return np.exp(-r * T) * np.sum(weights * payoff)
