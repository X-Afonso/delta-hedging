"""Plot sample GBM paths and the distribution of ln S(T) against theory."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm

ROOT = Path(__file__).resolve().parent.parent  # the delta-hedging folder
sys.path.insert(0, str(ROOT / "src"))

from gbm import simulate_gbm

S0, T, mu, sigma = 100.0, 1.0, 0.05, 0.20

# Left panel: 20 paths with daily steps (252 trading days in a year)
n_steps = 252
t = np.linspace(0, T, n_steps + 1)
few = simulate_gbm(S0, T, mu, sigma, n_steps, 20, seed=1)

# Right panel: ln S(T) from 100 000 paths, against its theoretical normal N(m, s^2)
x = np.log(simulate_gbm(S0, T, mu, sigma, 12, 100_000, seed=42)[:, -1])
m = np.log(S0) + (mu - 0.5 * sigma**2) * T
s = sigma * np.sqrt(T)
grid = np.linspace(m - 4 * s, m + 4 * s, 200)

blue, ink = "#257de0", "#191919"
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.plot(t, few.T, color=blue, linewidth=0.8, alpha=0.6)
ax1.plot(t, S0 * np.exp(mu * t), color=ink, linestyle="--", linewidth=1.2)
ax1.text(T, S0 * np.exp(mu * T), " E[S(t)]", va="center", color=ink)
ax1.set_xlabel("Time t (years)")
ax1.set_ylabel("Price S(t)")
ax1.set_title("20 GBM paths (S0 = 100, μ = 5%, σ = 20%)", fontsize=10)

ax2.hist(x, bins=80, density=True, color=blue, alpha=0.35)
ax2.plot(grid, norm.pdf(grid, m, s), color=ink, linewidth=1.5)
ax2.text(m + 1.1 * s, norm.pdf(m + 1.1 * s, m, s), f"  theory: N({m:.3f}, {s:.1f}²)",
         va="bottom", color=ink)
ax2.set_xlabel("ln S(T)")
ax2.set_ylabel("Density")
ax2.set_title("ln S(T) from 100 000 paths vs theory", fontsize=10)

for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "gbm_paths.png", dpi=150)
plt.show()