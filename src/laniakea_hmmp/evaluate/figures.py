"""Shared plotting helpers, so every figure enforces the same colour scales.

The true/pred/residual slice figure is produced from four different entry points
(``plot_vis.py``, ``train_real.py``, ``train_real_dist.py``, ``eval_saved_model.py``).
Duplicating the plotting code meant each copy called ``imshow`` without ``vmin``/``vmax``,
which auto-scales *every panel independently* -- so the true panel could top out at 30
while the prediction topped out at 36, even though the caption claimed the panels share
one colour scale. That is a visible contradiction a referee will catch.

Fix: one function, one rule --
  * true and prediction share ``vmin=0, vmax=<high percentile of BOTH>``
  * the residual is symmetric about zero at the same percentile
and the ranges actually used are returned so they can be printed or recorded.
"""
from __future__ import annotations

import numpy as np

__all__ = ["shared_scales", "plot_true_pred_residual"]


def shared_scales(true_grid: np.ndarray, pred_grid: np.ndarray, residual_grid: np.ndarray,
                  pct: float = 99.9) -> tuple[tuple[float, float], tuple[float, float]]:
    """Colour limits shared by the panels.

    Returns ``((vmin, vmax), (rmin, rmax))`` where the first pair is used by BOTH the true
    and the prediction panel, and the second is the symmetric residual range.

    A percentile rather than the absolute maximum is used so a single extreme cell cannot
    wash out the whole image; the same percentile is applied to both fields, which is what
    makes the two panels comparable.
    """
    t = np.asarray(true_grid, dtype=np.float64)
    p = np.asarray(pred_grid, dtype=np.float64)
    r = np.asarray(residual_grid, dtype=np.float64)

    vmax = float(max(np.percentile(t, pct), np.percentile(p, pct)))
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = float(max(np.nanmax(t), np.nanmax(p), 1e-6))
    rmax = float(np.percentile(np.abs(r), pct))
    if not np.isfinite(rmax) or rmax <= 0:
        rmax = float(max(np.nanmax(np.abs(r)), 1e-6))
    return (0.0, vmax), (-rmax, rmax)


def plot_true_pred_residual(true_grid: np.ndarray, pred_grid: np.ndarray, path: str,
                            grid_n: int, box_len: float, pct: float = 99.9,
                            title_suffix: str = "") -> dict:
    """Write the three-panel slice figure with genuinely shared colour scales.

    ``true_grid`` and ``pred_grid`` are 3-D CIC grids; the central z-slice is plotted.
    Returns the colour limits used so the caller can record them in its JSON.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mid = grid_n // 2
    t = np.asarray(true_grid)[..., mid]
    p = np.asarray(pred_grid)[..., mid]
    r = p - t
    (vmin, vmax), (rmin, rmax) = shared_scales(t, p, r, pct=pct)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    im0 = axes[0].imshow(t, origin="lower", cmap="inferno", aspect="auto",
                         vmin=vmin, vmax=vmax)
    axes[0].set_title("True" + title_suffix)
    plt.colorbar(im0, ax=axes[0], shrink=0.8)

    # Same limits as the true panel -- this is the point of the helper.
    im1 = axes[1].imshow(p, origin="lower", cmap="inferno", aspect="auto",
                         vmin=vmin, vmax=vmax)
    axes[1].set_title("HMMP pred" + title_suffix)
    plt.colorbar(im1, ax=axes[1], shrink=0.8)

    im2 = axes[2].imshow(r, origin="lower", cmap="RdBu_r", aspect="auto",
                         vmin=rmin, vmax=rmax)
    axes[2].set_title("Residual (pred - true)" + title_suffix)
    plt.colorbar(im2, ax=axes[2], shrink=0.8)

    for ax in axes:
        ax.set_xlabel("x [grid cells]")
        ax.set_ylabel("y [grid cells]")

    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)

    return {
        "path": path,
        "slice": f"z={mid} of {grid_n}^3",
        "cell_size_mpc_per_h": (box_len / grid_n) if grid_n else None,
        "shared_true_pred_range": [vmin, vmax],
        "residual_range": [rmin, rmax],
        "residual_percentile": pct,
    }
