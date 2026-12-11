"""Plot the P&L of hedging at 20% implied volatility when the realized one differs."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent  # the delta-hedging folder
sys.path.insert(0, str(ROOT / "src"))

from hedging import delta_hedge_pnl

S0, K, T, r = 100.0, 100.0, 1.0, 0.05
sigma_implied = 0.20
cases = [(0.15, "#00b894"), (0.20, "#257de0"), (0.25, "#f47230")]

fig, ax = plt.subplots(figsize=(7, 4))
bins = np.linspace(-6, 5, 111)
tallest = 0
for sigma_real, color in cases:
    pnl = delta_hedge_pnl(S0, K, T, r, sigma_real, r, 252, 20_000, seed=42, sigma_hedge=sigma_implied)
    counts, _, _ = ax.hist(pnl, bins=bins, color=color, alpha=0.5)
    ax.text(pnl.mean(), counts.max() * 1.03, f"realized {sigma_real:.0%}\nmean {pnl.mean():+.2f}",
            ha="center", va="bottom", fontsize=9, color="#191919")
    tallest = max(tallest, counts.max())

ax.set_ylim(0, 1.2 * tallest)
ax.set_xlabel("Final P&L")
ax.set_ylabel("Number of paths")
ax.set_title("Short call hedged daily at 20% implied vol (20 000 paths)", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "wrong_vol_pnl.png", dpi=150)
plt.show()