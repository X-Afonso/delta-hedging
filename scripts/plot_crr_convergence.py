"""Plot the CRR tree price converging to the Black-Scholes price as N grows."""
import sys
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent  # the delta-hedging folder
sys.path.insert(0, str(ROOT / "src"))

from binomial import crr_price
from black_scholes import call_price

# Textbook example: S = K = 100, one year, r = 5%, sigma = 20%
S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.20

Ns = list(range(1, 101))
tree = [crr_price(S, K, T, r, sigma, N, "call") for N in Ns]
bs = call_price(S, K, T, r, sigma)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(Ns, tree, color="#257de0", linewidth=1.5)
ax.axhline(bs, color="#666666", linestyle="--", linewidth=1)
ax.text(Ns[-1], bs + 0.08, f"Black-Scholes {bs:.4f}",
        ha="right", va="bottom", color="#191919")

ax.set_xlabel("Number of steps N")
ax.set_ylabel("Call price")
ax.set_title("CRR tree price vs number of steps (S = K = 100, r = 5%, σ = 20%, T = 1)", fontsize=10)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "crr_convergence.png", dpi=150)
plt.show()

