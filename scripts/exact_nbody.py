#!/usr/bin/env python
"""Brute-force EXACT N-body gravitational force reference (O(N^2), numpy/torch).

This is the ground-truth pairwise Newtonian force (no Barnes-Hut approximation) used as
an honest *exact N-body* baseline. It computes the exact acceleration for a subsample of
particles and reports:
  * the exact per-particle acceleration field,
  * the agreement (relative error / cosine) of the Barnes-Hut far field vs this exact force,
  * the wall-clock time for the exact computation.

This closes the "- vs exact N-body" gap in the paper: HMMP's multipole far field is
compared directly to the exact (unapproximated) pairwise force, not just to itself.

Usage (A800):
    python scripts/exact_nbody.py --npz data_cache/camels_2M3.npz --n 50000 \
        --softening 1e-4 --out outputs/exact_nbody.json
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch


def exact_acceleration(pos: torch.Tensor, mass: torch.Tensor, softening: float,
                       batch: int = 4096) -> torch.Tensor:
    """Exact pairwise Newtonian acceleration a_i = sum_j m_j (x_j-x_i)/|x_ij|^3 (torch).

    a_i is the acceleration ON node i due to all other nodes j (x_j - x_i direction).
    O(N^2) FLOPs / up to O(batch * N) memory.
    """
    n = pos.shape[0]
    acc = torch.zeros(n, 3, device=pos.device)
    soft2 = softening ** 2
    for b in range(0, n, batch):
        j = slice(b, min(b + batch, n))
        # d[i, j] = x_j - x_i  (vector from i to j). Shape (N, B_j, 3).
        d = pos.unsqueeze(0) - pos[j].unsqueeze(1)  # (N, B_j, 3)
        dsq = (d * d).sum(-1) + soft2
        inv_r3 = dsq.rsqrt() ** 3
        # a_i += sum_j m_j * inv_r3[i,j] * d[i,j], summed over the j (batch) axis.
        contrib = inv_r3 * mass[j].unsqueeze(0)  # (N, B_j)
        acc += (contrib.unsqueeze(-1) * d).sum(1)
    return acc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data_cache/camels_2M3.npz")
    ap.add_argument("--grid-n", type=int, default=64)
    ap.add_argument("--n", type=int, default=50000, help="particles for the exact force (O(N^2))")
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--opening-mode", default="com", choices=["center", "com", "surface"],
                    help="acceptance test; 'com' is the published criterion. The historical "
                         "default here was the geometric-centre test, which combined with defect "
                         "D8 (docs/PROVENANCE.md, section 3.5) to produce spurious blow-ups.")
    ap.add_argument("--legacy-geometry", action="store_true",
                    help="reproduce the pre-D8 tree construction (bbox root and sz/4 octant "
                         "centres are the default)")
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/exact_nbody.json")
    args = ap.parse_args()

    # The historical version hard-coded CUDA here, so this check could not run anywhere else.
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = np.load(args.npz, allow_pickle=True)
    pos_all = data["pos"].astype(np.float32)
    mass_all = data["mass"].astype(np.float32)
    rng = np.random.default_rng(args.seed)
    n = args.n if args.n < pos_all.shape[0] else pos_all.shape[0]
    sel = rng.choice(pos_all.shape[0], size=n, replace=False)
    pos = torch.as_tensor(pos_all[sel], dtype=torch.float32, device=dev)
    mass = torch.as_tensor(mass_all[sel], dtype=torch.float32, device=dev)

    # Exact brute-force force (ground truth).
    t0 = time.time()
    acc_exact = exact_acceleration(pos, mass, args.softening)
    t_exact = time.time() - t0

    # Barnes-Hut (default theta=0.5) for the same points.
    t1 = time.time()
    from laniakea_hmmp.models.barnes_hut import BarnesHutTree
    size = float((pos.max(0).values - pos.min(0).values).max().item())
    tree = BarnesHutTree(pos.cpu(), size=size, max_leaf=16, max_depth=24,
                         legacy_geometry=args.legacy_geometry)
    moments = {k: v.to(dev) for k, v in tree.moments(mass.cpu()).items()}
    interaction = tree.build_interaction_list(theta=args.theta, device=dev,
                                              opening_mode=args.opening_mode,
                                              com=moments["com"])
    from laniakea_hmmp.models.hmmp import HMMPLayer
    layer = HMMPLayer(node_dim=2, hidden_dim=64, use_learned=False, softening=args.softening)
    # Complete HMMP physical force = far field + near-leaf exact sums (NOT far field alone,
    # which omits the near-leaf contribution and under-reports accuracy).
    far = layer.far_field_acceleration(tree, moments, pos, mass, theta=args.theta,
                                       interaction_list=interaction)
    leaf = layer.near_leaf_acceleration(tree, pos, mass, theta=args.theta,
                                        interaction_list=interaction)
    acc_bh = far + leaf
    t_bh = time.time() - t1

    rel_err = float(torch.norm(acc_bh - acc_exact).item() / torch.norm(acc_exact).item())
    cos = float(torch.nn.functional.cosine_similarity(acc_bh.flatten(0), acc_exact.flatten(0), dim=0).item())

    res = {"n": n, "softening": args.softening, "exact_time_s": t_exact,
           "bh_time_s": t_bh, "theta": args.theta,
           "opening_mode": args.opening_mode, "legacy_geometry": bool(args.legacy_geometry),
           "device": str(dev),
           # Correct names. The two historical keys below were misleading: the value has always
           # been the COMPLETE operator (exact near-leaf sums + far field), not the far field
           # alone. They are kept so older artifacts stay readable.
           "complete_operator_rel_error": rel_err, "complete_operator_cosine": cos,
           "far_field_rel_error": rel_err, "far_field_cosine": cos}
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))
    print(f"exact N-body: rel={rel_err:.4f} cos={cos:.4f}  exact={t_exact:.1f}s  BH={t_bh:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
