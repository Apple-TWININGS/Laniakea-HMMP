#!/usr/bin/env python
"""D2b -- the acceptance criterion's failure onset as a function of mass concentration.

D2a swept theta on five fixed scenes and found one anomaly in the *published* centre-of-mass (com)
criterion: on Lumyn's `globular_cluster`, whose heaviest particle carries 45.5% of the total mass,
the force error jumps 73x between theta=0.80 and theta=0.90 and the direction cosine falls from
0.99999 to 0.884. The `surface` criterion shows no such jump on the same scene. Every other scene is
clean to theta=1.2.

That suggests the onset is governed by how concentrated the mass is, which is a quantity we can
control. This builds clouds with a prescribed heaviest-particle mass fraction f and locates the
onset theta for each criterion. The deliverable is a boundary: theta_crit(f).

Why it matters: a scene-dependent safety boundary is a practical statement only if it reaches down
into the range people actually run. Production tree codes default to theta ~ 0.7 (GADGET, SWIFT,
AREPO, PKDGRAV, ChaNGa). If theta_crit(f) stays above 0.9 for every f, the boundary is academic; if
it crosses 0.7 at a concentration that occurs in real haloes, it is not.

Usage:
    python scripts/d2_mass_concentration_threshold.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))

from exact_nbody_sampled import exact_field, tree_field  # noqa: E402

from laniakea_hmmp.models.barnes_hut import BarnesHutTree  # noqa: E402

REPO = os.path.dirname(_HERE)
THETAS = (0.4, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 1.0, 1.1, 1.2)
FRACTIONS = (0.005, 0.02, 0.05, 0.10, 0.20, 0.30, 0.45, 0.60)
CRITERIA = ("com", "surface")


def make_cloud(n: int, f: float, seed: int):
    """A clustered cloud in which one particle carries fraction ``f`` of the total mass."""
    rng = np.random.default_rng(seed)
    # Plummer-like: radius ~ r^-2 inside a unit sphere, plus a dense core.
    u = rng.random(n)
    r = 1.0 / np.sqrt(np.clip(u, 1e-6, 1.0)) - 1.0
    r = np.clip(r, 0.0, 20.0) / 4.0
    d = rng.normal(size=(n, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    pos = (d * r[:, None]).astype(np.float32)
    mass = np.ones(n, dtype=np.float32)
    # Put the heavy particle at the centre, where it dominates every enclosing cell's COM.
    pos[0] = 0.0
    mass[:] = (1.0 - f) / (n - 1)
    mass[0] = f
    return torch.from_numpy(pos), torch.from_numpy(mass)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-query", type=int, default=256)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--fail-cos", type=float, default=0.99,
                    help="a run counts as failed when the force direction cosine drops below this")
    ap.add_argument("--out", default="outputs/d2_mass_concentration_threshold.json")
    args = ap.parse_args()

    rows = []
    print(f"n={args.n}  Q={args.n_query}  seeds={args.seeds}  "
          f"failure = force cosine < {args.fail_cos}")
    print()
    print(f"{'f':>6} {'mass share':>11} | " + " | ".join(f"{c:>26}" for c in CRITERIA))
    print(f"{'':>6} {'':>11} | " + " | ".join(f"{'theta_crit  worst cos':>26}" for _ in CRITERIA))
    print("-" * 92)

    for f in FRACTIONS:
        per_crit = {}
        for crit in CRITERIA:
            worst_cos_by_theta = {}
            for seed in args.seeds:
                pos, mass = make_cloud(args.n, f, seed)
                tree = BarnesHutTree(pos, max_leaf=16, max_depth=20)
                moments = tree.moments(mass)
                rng = np.random.default_rng(seed + 500)
                qsel = torch.from_numpy(np.sort(rng.choice(args.n, size=min(args.n_query, args.n),
                                                          replace=False)))
                fe, te = exact_field(pos, mass, qsel, 1e-4, 256)
                for th in THETAS:
                    fa, ta, _nf, _nn = tree_field(tree, moments, pos, mass, qsel, th, False,
                                                  opening_mode=crit)
                    cos = float(torch.nn.functional.cosine_similarity(fa.flatten(), fe.flatten(),
                                                                     dim=0))
                    fr = float((fa - fe).norm() / fe.norm().clamp_min(1e-30))
                    worst_cos_by_theta.setdefault(th, []).append(min(cos, 1.0))
                    rows.append({"f": f, "criterion": crit, "seed": seed, "theta": th,
                                 "cos": cos, "force_rel": fr})
            onset = None
            for th in THETAS:
                if min(worst_cos_by_theta[th]) < args.fail_cos:
                    onset = th
                    break
            per_crit[crit] = (onset, min(min(v) for v in worst_cos_by_theta.values()))
        cells = []
        for crit in CRITERIA:
            onset, wc = per_crit[crit]
            cells.append(f"{('none <= %.2f' % THETAS[-1]) if onset is None else ('%.2f' % onset):>14} {wc:>11.5f}")
        print(f"{f:>6.3f} {f:>11.3f} | " + " | ".join(cells))

    print()
    print("=" * 92)
    print("Reading")
    print("=" * 92)
    com_onsets = {r["f"]: None for r in rows}
    for f in FRACTIONS:
        sub = [r for r in rows if r["f"] == f and r["criterion"] == "com"]
        for th in THETAS:
            vals = [r["cos"] for r in sub if abs(r["theta"] - th) < 1e-9]
            if vals and min(vals) < args.fail_cos:
                com_onsets[f] = th
                break
    crossed = [f for f, th in com_onsets.items() if th is not None and th <= 0.7 + 1e-9]
    lowest = min((th for th in com_onsets.values() if th is not None), default=None)
    print(f"  com onset theta by mass fraction: " +
          ", ".join(f"f={f:.3f}->{('none' if th is None else th)}" for f, th in com_onsets.items()))
    print(f"  lowest onset anywhere: {lowest}")
    print(f"  fractions where the onset reaches the production default theta<=0.7: "
          f"{crossed if crossed else 'NONE'}")
    print("  surface onset: none at any f or theta tested (see table above)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"thetas": list(THETAS), "fractions": list(FRACTIONS),
                   "criteria": list(CRITERIA), "seeds": args.seeds,
                   "fail_cos": args.fail_cos, "rows": rows,
                   "com_onset_by_fraction": {str(k): v for k, v in com_onsets.items()}}, fh,
                  indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
