"""Run the self-certifying iterator on the SHIPPED operator, by refining the opening angle.

This is the production-ready half of `src/laniakea_hmmp/models/selfcertify.py`: it needs no new
far-field code, because the accuracy knob it iterates is theta, which the existing operator
already accepts. The complete operator (exact near leaves + truncated far field) is evaluated at
a descending sequence of opening angles on one tree, and the surpluses between consecutive angles
are turned into a per-node error bar and a Richardson extrapolant.

What is reported, per seed and per level:
    err        ||field_theta - brute force||          the truth
    |err|/|s|  estimator size                         1.0 means the surplus IS the error
    align      -cos(err, s)                           1.0 means the right direction
    gain       err(finer) / err(extrapolant)          >1 means the iteration helped
    rho        signed projected surplus ratio         the geometric factor the law predicts

The angle family changes the interaction list between levels, so the surplus certifies the pair
(truncation, list change) and not truncation alone. That is stated rather than hidden: it is a
different object from the order-refinement surplus measured in
``scripts/selfcertify_surplus.py``, which holds the list fixed.

Usage:
    python scripts/selfcertify_operator.py --n 20000 --n-query 4096 \
        --thetas 0.80 0.60 0.40 0.30 0.20 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from exact_nbody_sampled import exact_field, tree_field           # noqa: E402
from laniakea_hmmp.models.barnes_hut import BarnesHutTree          # noqa: E402
from laniakea_hmmp.models.selfcertify import SurplusIterator       # noqa: E402


def clustered_cloud(rng: np.random.Generator, n: int, box: float = 100.0) -> np.ndarray:
    """A lognormal-clustered cloud: a Gaussian random field smoothed into a few lumps.

    Equal-mass by construction (the CAMELS subsample this repository compares against is
    equal-mass), clustered so that the tree has a realistic dynamic range of cell populations.
    """
    n_lumps = max(4, int(np.sqrt(n) / 8))
    centers = rng.random((n_lumps, 3)) * box
    weights = rng.random(n_lumps) ** 2 + 0.05
    weights /= weights.sum()
    counts = rng.multinomial(n, weights)
    pts = []
    for c, k in zip(centers, counts):
        if k == 0:
            continue
        sigma = box * (0.01 + 0.05 * rng.random())
        pts.append(c + rng.normal(scale=sigma, size=(k, 3)))
    pos = np.concatenate(pts, axis=0)
    pos = np.clip(pos, 0.0, box - 1e-6)
    return pos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--n-query", type=int, default=4096)
    ap.add_argument("--thetas", type=float, nargs="+", default=[0.80, 0.60, 0.40, 0.30, 0.20])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--quadrupole", action="store_true")
    ap.add_argument("--opening-mode", default="com",
                    choices=["com", "center", "surface"])
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--max-leaf", type=int, default=16)
    ap.add_argument("--max-depth", type=int, default=24)
    ap.add_argument("--tolerance", type=float, default=None,
                    help="stop the iterator once the relative bar falls below this")
    ap.add_argument("--out", default="outputs/selfcertify_operator.json")
    args = ap.parse_args()

    dev = torch.device("cpu")
    rows = []
    print("Self-certification on the shipped operator, by opening-angle refinement")
    print(f"  N={args.n}, Q={args.n_query}, quadrupole={args.quadrupole}, "
          f"opening_mode={args.opening_mode}")
    print(f"  theta ladder (coarsest first): {args.thetas}")
    print()

    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        pos_np = clustered_cloud(rng, args.n)
        pos = torch.tensor(pos_np, dtype=torch.float32, device=dev)
        mass = torch.ones(args.n, dtype=torch.float32, device=dev)
        qsel = torch.tensor(rng.choice(args.n, size=min(args.n_query, args.n), replace=False),
                            dtype=torch.long, device=dev)

        tree = BarnesHutTree(pos.detach().cpu(), max_leaf=args.max_leaf,
                             max_depth=args.max_depth)
        moments = tree.moments(mass.detach().cpu())

        levels, names = [], []
        for th in args.thetas:
            def make(th=th):
                def _f() -> torch.Tensor:
                    _fa, ta, _nf, _nn = tree_field(
                        tree, moments, pos, mass, qsel, th, args.quadrupole,
                        opening_mode=args.opening_mode)
                    # tree_field allocates for the query set only when query_nodes is given
                    return ta.clone()
                return _f
            levels.append(make())
            names.append(f"theta={th}")

        t0 = time.time()
        it = SurplusIterator(levels, names, tolerance=args.tolerance)
        res = it.run()
        t_iter = time.time() - t0

        chunk = max(1, min(256, int(4.0e7 // max(args.n, 1))))
        fe, te = exact_field(pos, mass, qsel, args.softening, chunk)
        ref = te

        print(f"  seed {seed}:  ({t_iter:.1f}s for {len(res.values)} operator evaluations)")
        print(f"    {'level':>12} {'err':>12} {'|err|/|s|':>10} {'align':>8} "
              f"{'rho':>8} {'gain':>7}")
        for i, v in enumerate(res.values):
            err = float((v - ref).flatten().norm())
            line = f"    {res.levels[i]:>12} {err:>12.5e} "
            if i > 0:
                s = res.surpluses[i - 1]
                sn = float(s.flatten().norm())
                rat = err / sn if sn > 0 else float("nan")
                d = (v - ref)
                align = (float(-(d * s).sum() / (d.flatten().norm() * sn))
                         if sn > 0 and float(d.flatten().norm()) > 0 else float("nan"))
                rho = res.rho[i - 1] if i - 1 < len(res.rho) else float("nan")
                # gain of the extrapolant built from levels (i-1, i) over level i alone
                rho_here = res.rho[i - 2] if i - 2 >= 0 and i - 2 < len(res.rho) else None
                if rho_here is not None and abs(rho_here) < 1.0:
                    pred = res.values[i - 1] + s / (1.0 - rho_here)
                    e_pred = float((pred - ref).flatten().norm())
                    gain = err / e_pred if e_pred > 0 else float("nan")
                else:
                    gain = float("nan")
                line += f"{rat:>10.3f} {align:>8.3f} {rho:>8.3f} {gain:>7.2f}"
            else:
                line += f"{'':>10} {'':>8} {'':>8} {'':>7}"
            print(line)

        err_finest = float((res.values[-1] - ref).flatten().norm())
        err_extrap = float((res.estimate - ref).flatten().norm())
        bar = float(res.error_bar.flatten().norm())
        print(f"    finest theta={args.thetas[-1]}: err {err_finest:.5e}   "
              f"extrapolated: err {err_extrap:.5e}   "
              f"gain {err_finest / err_extrap if err_extrap > 0 else float('nan'):.2f}x   "
              f"bar {bar:.5e}   err/bar {err_extrap / bar if bar > 0 else float('nan'):.3f}")
        print()
        rows.append({
            "seed": seed, "n": args.n, "n_query": int(qsel.numel()),
            "thetas": args.thetas, "quadrupole": bool(args.quadrupole),
            "opening_mode": args.opening_mode, "time_iter_s": t_iter,
            "err_per_level": [float((v - ref).flatten().norm()) for v in res.values],
            "rho": res.rho, "err_finest": err_finest, "err_extrap": err_extrap,
            "bar": bar, "bar_calibration": (err_extrap / bar) if bar > 0 else None,
            "gain_vs_finest": (err_finest / err_extrap) if err_extrap > 0 else None,
        })

    print("=" * 100)
    print("Reading")
    print("=" * 100)
    cals = [r["bar_calibration"] for r in rows if r["bar_calibration"]]
    gains = [r["gain_vs_finest"] for r in rows if r["gain_vs_finest"]]
    if cals:
        print(f"  bar calibration err/bar : median {np.median(cals):.3f}, "
              f"range [{min(cals):.3f}, {max(cals):.3f}]   (~1 = the bar is honest)")
    if gains:
        print(f"  extrapolation gain      : median {np.median(gains):.2f}x, "
              f"range [{min(gains):.2f}, {max(gains):.2f}]")
    print()
    print("  This is the ANGLE family: the interaction list changes between levels, so the surplus")
    print("  certifies truncation plus list change together. The ORDER family")
    print("  (scripts/selfcertify_surplus.py) holds the list fixed and isolates truncation, but")
    print("  needs an order-general far field the shipped operator does not yet have.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"config": vars(args), "rows": rows}, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
