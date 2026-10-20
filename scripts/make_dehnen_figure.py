import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

n = np.arange(0, 7)
force = n + 1.0
second = np.sqrt(1.5) * (n + 1.0) * (n + 2.0)

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6))
ax = axes[0]
ax.plot(n, force, "o-", color="#1f77b4", lw=1.6, ms=4,
        label=r"force (classical, Dehnen shape): $n+1$")
ax.plot(n, second, "s-", color="#d62728", lw=1.6, ms=4,
        label=r"second derivative (this work): $\sqrt{3/2}(n+1)(n+2)$")
ax.set_yscale("log")
ax.set_xlabel("omitted order $n$")
ax.set_ylabel("exact per-order factor")
ax.set_xticks(n)
ax.grid(True, which="both", alpha=0.25, lw=0.5)
ax.legend(fontsize=6.6, loc="upper left", frameon=False)

ax = axes[1]
ratio = second / force
ax.plot(n, ratio, "o-", color="#2ca02c", lw=1.6, ms=4)
ax.set_xlabel("omitted order $n$")
ax.set_ylabel("second / force constant")
ax.set_xticks(n)
ax.grid(True, alpha=0.25, lw=0.5)
ax.annotate(r"$\sqrt{3/2}\,(n+2)$", xy=(4, ratio[4]), xytext=(1.5, ratio[4] + 2.0),
            fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.7))

fig.tight_layout(pad=0.4)
for ext in ("pdf", "png"):
    fig.savefig(f"figures/fig_dehnen_vs_second.{ext}", dpi=200, bbox_inches="tight")
print("wrote figures/fig_dehnen_vs_second.pdf/.png")
