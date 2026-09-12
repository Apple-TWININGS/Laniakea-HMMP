#!/usr/bin/env python
"""Does the second-derivative error misclassify *environments that matter*?

Motivation. Section 4.3 of the paper reports that at the operating point the approximate tidal
tensor puts 5-7% of nodes in a different Zel'dovich class than the exact tensor. As a bare number
that is neither reassuring nor alarming: a classification flip in an empty void means nothing,
while a flip on a filament spine is a statement about where galaxies actually form. This script
weights the same measurement by environment, which is the cheapest way to turn a numerical error
statistic into a cosmic-web (and therefore cosmological) statement.

Method. For each query node:
  * exact tidal tensor            -> exact_field.exact_force_and_tidal
  * approximate tidal tensor      -> the shipped operator, p=0 and p=1, same tree and list
  * Zel'dovich class              -> number of positive eigenvalues (0 void-like .. 3 cluster-like)
  * environment                   -> k-NN density: rho ~ k / r_k^3, r_k the distance to the k-th
                                     nearest neighbour inside the same particle set (self excluded)

then bin the nodes by density and report, per bin: the class-flip rate, the share of ALL flips that
fall in that bin, the exact class mixture, and the eigenvalue scale (which is the mechanism: in a
low-density region the tidal tensor is weak and its eigenvalues nearly degenerate, so the class is
intrinsically fragile).

Reading it. If the flips concentrate in the low-density bins, the honest conclusion is that the
error lives where the classification carries little information --- a useful, positive statement.
If they concentrate in the high-density bins, that is the opposite and a much sharper warning,
because those nodes are the ones a downstream analysis actually uses.

    python scripts/eval_misclassification_vs_environment.py --npz data_cache/camels_2M3.npz
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exact_nbody_sampled import exact_field, tree_field  # noqa: E402

from laniakea_hmmp.models.barnes_hut import BarnesHutTree  # noqa: E402


def knn_density(pos: torch.Tensor, query: torch.Tensor, k: int = 32, chunk: int = 128) -> torch.Tensor:
    """k-th-nearest-neighbour density proxy, k / r_k^3, self excluded. Monotone in density."""
    n = pos.shape[0]
    out = torch.empty(query.numel(), dtype=pos.dtype)
    for s in range(0, query.numel(), chunk):
        e = min(s + chunk, query.numel())
        qi = query[s:e]
        d = torch.cdist(pos[qi], pos)                      # (c, N)
        rows = torch.arange(e - s)
        d[rows, qi] = float("inf")                         # exclude self
        r_k = d.kthvalue(k, dim=1).values                  # (c,)
        out[s:e] = k / r_k.clamp_min(1e-12) ** 3
    return out


def zeldovich_class(tidal: torch.Tensor) -> torch.Tensor:
    """Number of positive eigenvalues: 0 void-like, 3 cluster-like."""
    lam = torch.linalg.eigh(tidal)[0]
    return (lam > 0).sum(dim=-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--n-query", type=int, default=4096)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--knn", type=int, default=32)
    ap.add_argument("--n-bins", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-leaf", type=int, default=8)
    ap.add_argument("--max-depth", type=int, default=20)
    ap.add_argument("--size-pad", type=float, default=1.05)
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--out", default="outputs/misclassification_vs_environment.json")
    args = ap.parse_args()

    dev = torch.device("cpu")
    rng = np.random.default_rng(args.seed)
    data = np.load(args.npz, allow_pickle=True)
    n_tot = data["pos"].shape[0]
    n = min(args.n, n_tot)
    sel = np.sort(rng.choice(n_tot, size=n, replace=False)) if n_tot > n else np.arange(n_tot)
    pos = torch.from_numpy(data["pos"][sel].astype(np.float32))
    mass = torch.from_numpy(data["mass"][sel].astype(np.float32))
    center = pos.mean(0).detach()
    size = float((pos.max(0).values - pos.min(0).values).max().item()) * args.size_pad
    tree = BarnesHutTree(pos, center=center, size=size, max_leaf=args.max_leaf,
                         max_depth=args.max_depth)
    moments = tree.moments(mass)

    qsel = torch.from_numpy(np.sort(rng.choice(n, size=min(args.n_query, n), replace=False)))
    chunk = max(1, min(256, int(4.0e7 // max(n, 1))))
    _fe, te = exact_field(pos, mass, qsel, args.softening, chunk)
    cls_exact = zeldovich_class(te)

    density = knn_density(pos, qsel, k=args.knn)
    lam_scale = torch.linalg.eigh(te)[0].abs().max(dim=-1).values     # eigenvalue scale per node
    abs2 = torch.linalg.eigh(te)[0].abs()
    top2 = abs2.topk(2, dim=-1).values
    separation = top2[:, 0] / top2[:, 1].clamp_min(1e-30)

    order = torch.argsort(density)
    bins = torch.chunk(order, args.n_bins)

    rows = []
    print(f"[camels] n={n} Q={int(qsel.numel())} theta={args.theta} knn={args.knn} "
          f"opening=com max_leaf={args.max_leaf}")
    print(f"{'density bin':>11} {'median rho':>11} {'class mix (0/1/2/3)':>22} "
          f"{'p0 flip':>9} {'p1 flip':>9} {'share of p0 flips':>18}")
    for bi, idx in enumerate(bins):
        res = {}
        for order_p in (0, 1):
            _fa, ta, _nf, _nn = tree_field(tree, moments, pos, mass, qsel, args.theta,
                                           bool(order_p), opening_mode="center")
            res[order_p] = (zeldovich_class(ta) != cls_exact)
        mix = [float((cls_exact[idx] == k).float().mean().item()) for k in range(4)]
        row = {
            "bin": bi, "n_nodes": int(idx.numel()),
            "density_min": float(density[idx].min().item()),
            "density_max": float(density[idx].max().item()),
            "density_median": float(density[idx].median().item()),
            "class_mix": mix,
            "flip_rate_p0": float(res[0][idx].float().mean().item()),
            "flip_rate_p1": float(res[1][idx].float().mean().item()),
            "share_of_all_p0_flips": float(res[0][idx].sum().item() / max(res[0].sum().item(), 1)),
            "share_of_all_p1_flips": float(res[1][idx].sum().item() / max(res[1].sum().item(), 1)),
            "median_eigenvalue_scale": float(lam_scale[idx].median().item()),
            "median_separation": float(separation[idx].median().item()),
        }
        rows.append(row)
        print(f"{bi:>11} {row['density_median']:>11.4g} "
              f"{'/'.join(f'{m:.2f}' for m in mix):>22} "
              f"{row['flip_rate_p0']:>9.4f} {row['flip_rate_p1']:>9.4f} "
              f"{row['share_of_all_p0_flips']:>18.3f}")

    flips0 = rows[0]["flip_rate_p0"], rows[-1]["flip_rate_p0"]
    lo_share = float(np.mean([r["share_of_all_p0_flips"] for r in rows[: args.n_bins // 2]]))
    hi_share = float(np.mean([r["share_of_all_p0_flips"] for r in rows[args.n_bins // 2:]]))
    verdict = ("CONCENTRATED IN THE LOW-DENSITY HALF" if lo_share > hi_share
               else "CONCENTRATED IN THE HIGH-DENSITY HALF")
    print(f"\nflip rate p=0: lowest-density bin {flips0[0]:.4f} vs highest {flips0[1]:.4f}")
    print(f"share of all p=0 flips: low-density half {lo_share:.3f} vs high-density half {hi_share:.3f}")
    print(f"-> misclassification is {verdict}")

    out = {"n": n, "n_query": int(qsel.numel()), "theta": args.theta, "knn": args.knn,
           "n_bins": args.n_bins, "max_leaf": args.max_leaf, "seed": args.seed,
           "overall_flip_rate_p0": float(np.mean([r["flip_rate_p0"] for r in rows])),
           "share_low_density_half": lo_share, "share_high_density_half": hi_share,
           "verdict": verdict, "rows": rows}
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
