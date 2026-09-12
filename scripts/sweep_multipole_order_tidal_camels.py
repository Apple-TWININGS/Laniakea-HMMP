#!/usr/bin/env python
"""The multipole-ORDER shift of the tidal tensor, measured on the real CAMELS snapshots.

`scripts/sweep_multipole_order_tidal.py` established the order shift on the synthetic series
(and reproduced the published force numbers bit-for-bit). This script asks the same question on
the data the paper actually quotes, reusing the *same* operator implementation as the section 1a
validation (`scripts/exact_nbody_sampled.py`) so no second copy of the algebra exists.

For every theta it computes the complete operator twice on one shared interaction list --
p=0 (monopole) and p=1 (monopole + quadrupole) -- and scores both the force and the tidal tensor
against the exact N-body reference, then reports ``ratio(p=0)/ratio(p=1) * theta``.

Why this exists: the force `ratio*theta` is 1.19 on the synthetic cloud but 0.75 on CAMELS at
theta=0.5 with the sampled script's tree settings (max_leaf=16, size without the 1.05 pad). That
gap has to be understood before any "constant" is quoted in the paper -- it is either the near/far
partition (leaf size) or the data itself.

    python scripts/sweep_multipole_order_tidal_camels.py --npz camels_2M3.npz --n 100000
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


def per_node_rel_err(approx: torch.Tensor, exact: torch.Tensor) -> torch.Tensor:
    flat_a = approx.flatten(1) if approx.dim() > 2 else approx
    flat_e = exact.flatten(1) if exact.dim() > 2 else exact
    num = (flat_a - flat_e).norm(dim=-1)
    return num / flat_e.norm(dim=-1).clamp_min(1e-30)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--n-query", type=int, default=2048)
    ap.add_argument("--theta-list", type=float, nargs="+",
                    default=[0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6])
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-leaf", type=int, default=16, help="matches exact_nbody_sampled.py")
    ap.add_argument("--max-depth", type=int, default=20)
    ap.add_argument("--opening-mode", default="center", choices=["center", "surface"],
                    help="centre-of-mass (classical) or distance-to-cell acceptance test")
    ap.add_argument("--size-pad", type=float, default=1.0,
                    help="root cell = extent * pad (sweep_multipole_order_tidal uses 1.05)")
    ap.add_argument("--out", default="outputs/multipole_order_sweep_tidal_camels.json")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    data = np.load(args.npz, allow_pickle=True)
    n_tot = data["pos"].shape[0]
    n = min(args.n, n_tot)
    rng = np.random.default_rng(args.seed)
    sel = np.sort(rng.choice(n_tot, size=n, replace=False)) if n_tot > n else np.arange(n_tot)
    pos = torch.from_numpy(data["pos"][sel].astype(np.float32)).to(dev)
    mass = torch.from_numpy(data["mass"][sel].astype(np.float32)).to(dev)
    center = pos.mean(0).detach().cpu()
    size = float((pos.max(0).values - pos.min(0).values).max().item()) * args.size_pad
    qsel = torch.from_numpy(
        np.sort(rng.choice(n, size=min(args.n_query, n), replace=False))
    ).to(dev)

    tree = BarnesHutTree(pos.detach().cpu(), center=center, size=size,
                         max_leaf=args.max_leaf, max_depth=args.max_depth)
    moments = tree.moments(mass.detach().cpu())

    chunk = max(1, min(256, int(4.0e7 // max(n, 1))))
    fe, te = exact_field(pos, mass, qsel, args.softening, chunk)

    out = {"n": n, "n_query": int(qsel.numel()), "seed": args.seed,
           "softening": args.softening, "max_leaf": args.max_leaf,
           "max_depth": args.max_depth, "size_pad": args.size_pad,
           "opening_mode": args.opening_mode,
           "mass_std": float(mass.std().item()),
           "rows": []}

    print(f"n={n} Q={int(qsel.numel())} mass_std={out['mass_std']:.3e} "
          f"|a_exact|={fe.norm().item():.6e} |T_exact|={te.norm().item():.6e}")
    print(f"{'theta':>6} | {'force p0':>10}{'p1':>10}{'ratio*th':>10} | "
          f"{'tidal p0':>10}{'p1':>10}{'ratio*th':>10}")

    for theta in args.theta_list:
        res = {}
        for order in (0, 1):
            fa, ta, n_far, n_near = tree_field(tree, moments, pos, mass, qsel, theta,
                                               bool(order), opening_mode=args.opening_mode)
            res[order] = {
                "force": per_node_rel_err(fa, fe),
                "tidal": per_node_rel_err(ta, te),
                "n_far": int(n_far), "n_near": int(n_near),
            }
        row = {"theta": theta, "n_far_entries": res[0]["n_far"],
               "n_near_entries": res[0]["n_near"]}
        for quantity in ("force", "tidal"):
            for order in (0, 1):
                per = res[order][quantity]
                row[f"p{order}_{quantity}_rel_err_mean"] = float(per.mean().item())
                row[f"p{order}_{quantity}_rel_err_median"] = float(per.median().item())
            p0 = row[f"p0_{quantity}_rel_err_mean"]
            p1 = row[f"p1_{quantity}_rel_err_mean"]
            row[f"ratio_{quantity}"] = (p0 / p1) if p1 > 0 else None
            row[f"ratio_times_theta_{quantity}"] = (
                row[f"ratio_{quantity}"] * theta if row[f"ratio_{quantity}"] else None)
        out["rows"].append(row)
        print(f"{theta:>6.2f} | {row['p0_force_rel_err_mean']:>10.6f}"
              f"{row['p1_force_rel_err_mean']:>10.6f}{row['ratio_times_theta_force']:>10.4f} | "
              f"{row['p0_tidal_rel_err_mean']:>10.6f}{row['p1_tidal_rel_err_mean']:>10.6f}"
              f"{row['ratio_times_theta_tidal']:>10.4f}")

    for quantity in ("force", "tidal"):
        vals = [r[f"ratio_times_theta_{quantity}"] for r in out["rows"]
                if r[f"ratio_times_theta_{quantity}"] is not None]
        out[f"ratio_times_theta_mean_{quantity}"] = float(np.mean(vals))
        out[f"ratio_times_theta_std_{quantity}"] = (
            float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        out[f"ratio_times_theta_rel_scatter_{quantity}"] = (
            float(np.std(vals, ddof=1) / np.mean(vals)) if len(vals) > 1 else 0.0)

    print(f"\nforce ratio*theta = {out['ratio_times_theta_mean_force']:.4f} "
          f"+- {out['ratio_times_theta_std_force']:.4f} "
          f"({out['ratio_times_theta_rel_scatter_force']:.2%})")
    print(f"tidal ratio*theta = {out['ratio_times_theta_mean_tidal']:.4f} "
          f"+- {out['ratio_times_theta_std_tidal']:.4f} "
          f"({out['ratio_times_theta_rel_scatter_tidal']:.2%})")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
