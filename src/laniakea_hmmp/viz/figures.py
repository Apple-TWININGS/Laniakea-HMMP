"""Paper-figure generation from real measured numbers.

Each function reads measured arrays (from the evaluation pipeline) and writes a PDF
into ``outputs/figures/``. These replace the manuscript's Appendix E placeholders.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"[figures] wrote {path}")


def make_theory_vs_empirical(data: dict[str, np.ndarray], out: str = "outputs/figures/fig1_left.pdf") -> None:
    """Figure 1 (left): analytical bound vs. measured multipole error vs. order p."""
    orders = data["orders"]
    rel_err = data["rel_err"]
    bound = data["bound"]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.semilogy(orders, bound, "o-", label="Analytical bound")
    ax.semilogy(orders, rel_err, "s--", label="Measured relative error")
    ax.set_xlabel("Multipole order $p$")
    ax.set_ylabel("Relative force error")
    ax.set_title("HMMP error: theory vs. empirical")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    _save(fig, out)


def make_scaling(data: dict[str, np.ndarray], out: str = "outputs/figures/fig1_right.pdf") -> None:
    """Figure 1 (right): scaling of HMMP vs. exact O(N^2) message passing."""
    n = data["n"]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.loglog(n, data["hmmp_time"], "o-", label="HMMP (near+far)")
    ax.loglog(n, data["exact_time"], "s--", label="Exact O(N$^2$)")
    ax.set_xlabel("Number of nodes $N$")
    ax.set_ylabel("Forward time (s)")
    ax.set_title("Scaling behaviour")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    _save(fig, out)


def make_power_spectrum(
    k_pred: np.ndarray,
    p_pred: np.ndarray,
    k_true: np.ndarray,
    p_true: np.ndarray,
    out: str = "outputs/figures/fig2.pdf",
) -> None:
    """Figure 2: reconstructed vs. true power spectrum (log-log)."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.loglog(k_true, p_true, "o-", label="N-body / true")
    ax.loglog(k_pred, p_pred, "s--", label="HMMP reconstructed")
    ax.set_xlabel("$k$ (h/Mpc)")
    ax.set_ylabel("$P(k)$ (arb.)")
    ax.set_title("Power spectrum reconstruction")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    _save(fig, out)


def make_topology(pred: np.ndarray, target: np.ndarray, out: str = "outputs/figures/fig3.pdf") -> None:
    """Figure 3: topological (sorted-density / persistence-style) comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, series, title in zip(
        axes,
        [np.sort(np.asarray(pred)), np.sort(np.asarray(target))],
        ["Neural loss landscape", "Cosmic density field"],
    ):
        ax.loglog(series, np.arange(len(series)) + 1, "-", lw=2)
        ax.set_title(title)
        ax.set_xlabel("value")
        ax.set_ylabel("rank order")
        ax.grid(True, alpha=0.3)
    fig.suptitle("Topological alignment of loss landscape and density field")
    _save(fig, out)
