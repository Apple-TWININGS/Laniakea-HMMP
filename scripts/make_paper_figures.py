#!/usr/bin/env python
"""Generate the paper's two figures from committed artifacts only.

Figure 1 (fig_error_vs_N.pdf): mean relative error against particle count, both multipole orders,
force and tidal. The point of the figure is that the force error is almost flat over a 1678x range in
N while the tidal error is systematically worse and rises again at the largest N -- which is hard to
see in a table of twelve numbers.

Figure 2 (fig_mean_vs_worst.pdf): the "a mean is not a bound" argument, drawn. Left: the per-node
relative error, mean against worst, over opening angle. Right: the principal-axis direction cosine,
mean against worst node. Both come from r1_hessian_error_structure.json, which is the artifact behind
tab:meannotbound.

No number here is invented: every plotted value is read from docs/provenance/artifacts/.

Usage: python scripts/make_paper_figures.py
"""
from __future__ import annotations

import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "docs", "provenance", "artifacts")
FIG = os.path.join(ROOT, "figures")

# Published rows of tab:sampled, transcribed from the artifacts by parsing file names.
PUBLISHED = []          # (N, Q, quad, force, tidal)
SECOND_Q = {}           # (N, quad) -> (force, tidal) at the other Q, where a second Q exists
for f in sorted(os.listdir(ART)):
    m = re.match(r"exact_sampled_fixed(_quad)?_n(\d+)_q(\d+)\.json$", f)
    if not m:
        continue
    j = json.load(open(os.path.join(ART, f), encoding="utf-8"))
    n, q, quad = int(m.group(2)), int(m.group(3)), bool(m.group(1))
    rec = (j["force"]["mean_rel_err"], j["tidal"]["mean_rel_err"])
    if (n, quad) == (10_000, False) or (n, quad) == (100_000, False) or \
       (n, quad) == (1_000_000, False) or (n, quad) == (16_777_216, False) or \
       (n, quad) == (10_000, True) or (n, quad) == (100_000, True) or \
       (n, quad) == (1_000_000, True) or (n, quad) == (16_777_216, True):
        pass
    PUBLISHED.append((n, q, quad, rec[0], rec[1]))

# the primary row per (N, quad) is the one whose Q matches the published table
PRIMARY_Q = {10_000: 512, 100_000: 2048, 1_000_000: 2048, 2_300_000: 1024, 16_777_216: 1024}


def build_fig1() -> str:
    series = {}
    for n, q, quad, force, tidal in PUBLISHED:
        if PRIMARY_Q.get(n) != q:
            continue
        series.setdefault((quad, "force"), []).append((n, force))
        series.setdefault((quad, "tidal"), []).append((n, tidal))

    # sampling range where a second Q setting exists, to show it does not move the picture
    rng = {}
    for n, q, quad, force, tidal in PUBLISHED:
        if PRIMARY_Q.get(n) == q:
            continue
        rng.setdefault((quad, "force"), {}).setdefault(n, []).append(force)
        rng.setdefault((quad, "tidal"), {}).setdefault(n, []).append(tidal)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    style = {
        (False, "force"): dict(color="C0", marker="o", ls="-", label=r"$p{=}0$ force"),
        (False, "tidal"): dict(color="C0", marker="s", ls="--", label=r"$p{=}0$ tidal"),
        (True, "force"):  dict(color="C3", marker="o", ls="-", label=r"$p{=}1$ force"),
        (True, "tidal"):  dict(color="C3", marker="s", ls="--", label=r"$p{=}1$ tidal"),
    }
    for key, pts in sorted(series.items()):
        pts = sorted(pts)
        x = [p[0] for p in pts]
        y = [p[1] for p in pts]
        ax.plot(x, y, **style[key])
        # overlay the alternate-Q value as a whisker, where one exists
        for n, vals in rng.get(key, {}).items():
            base = dict(pts)[n]
            lo, hi = min([base] + vals), max([base] + vals)
            ax.plot([n, n], [lo, hi], color=style[key]["color"], lw=3, alpha=0.25, solid_capstyle="butt")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"particle count $N$")
    ax.set_ylabel(r"per-node mean relative error")
    ax.grid(True, which="both", alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(r"Force error is flat over a $1678\times$ range in $N$; the tidal error is not",
                 fontsize=10)
    ax.axvline(2_300_000, color="0.6", lw=0.8, ls=":")
    ax.text(2_300_000 * 1.08, ax.get_ylim()[0] * 1.4, "published table", rotation=90,
            fontsize=7, color="0.4", va="bottom")
    out = os.path.join(FIG, "fig_error_vs_N.pdf")
    fig.tight_layout()
    fig.savefig(out)
    fig.savefig(out[:-4] + ".png", dpi=160)
    plt.close(fig)
    print("wrote", os.path.relpath(out, ROOT))
    return out


def build_fig2() -> str:
    j = json.load(open(os.path.join(ART, "r1_hessian_error_structure.json"), encoding="utf-8"))
    rows = sorted(j["rows"], key=lambda r: r["theta"])
    th = [r["theta"] for r in rows]
    mean = [r["mean_abs_err"] for r in rows]
    worst = [r["max_abs_err"] for r in rows]
    ratio = [r["worst_over_mean"] for r in rows]
    cos_mean = [r["cos_mean"] for r in rows]
    cos_min = [r["cos_min"] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))

    ax = axes[0]
    ax.plot(th, mean, "o-", color="C0", label="mean over nodes")
    ax.plot(th, worst, "s--", color="C3", label="worst node")
    ax.set_yscale("log")
    ax.set_xlabel(r"opening angle $\theta$")
    ax.set_ylabel(r"per-node $\|\Delta T\|_F$ (relative)")
    ax.grid(True, which="both", alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=8)
    for t, m, w, r in zip(th, mean, worst, ratio):
        ax.annotate(f"{r:.1f}$\\times$", (t, np.sqrt(m * w)), ha="center", va="center",
                    fontsize=8, color="0.3",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
    ax.set_title("the mean is not the error", fontsize=10)

    ax = axes[1]
    ax.plot(th, cos_mean, "o-", color="C0", label="mean over nodes")
    ax.plot(th, cos_min, "s--", color="C3", label="worst node")
    ax.set_xlabel(r"opening angle $\theta$")
    ax.set_ylabel("principal-axis direction cosine")
    ax.grid(True, alpha=0.25, lw=0.5)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.annotate(f"{cos_min[-1]:.3f}", (th[-1], cos_min[-1]), textcoords="offset points",
                xytext=(-6, 8), fontsize=8, color="C3", ha="right")
    ax.annotate(f"{cos_mean[-1]:.5f}", (th[-1], cos_mean[-1]), textcoords="offset points",
                xytext=(-6, -14), fontsize=8, color="C0", ha="right")
    ax.set_title("principal axis: the mean hides the worst node", fontsize=9)

    out = os.path.join(FIG, "fig_mean_vs_worst.pdf")
    fig.tight_layout()
    fig.savefig(out)
    fig.savefig(out[:-4] + ".png", dpi=160)
    plt.close(fig)
    print("wrote", os.path.relpath(out, ROOT))
    return out


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    build_fig1()
    build_fig2()
