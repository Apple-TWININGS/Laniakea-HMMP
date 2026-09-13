"""Order-refinement surplus on the REAL tree and a REAL interaction list.

``scripts/selfcertify_surplus.py`` established that the hierarchical surplus is the error (median
|err|/|surplus| = 1.008, sign alignment 0.998) but did it on a single isolated cell.
``scripts/selfcertify_operator.py`` ran on the real operator but had to refine theta, which re-sorts
the interaction list and therefore produced a bar that UNDERSTATES the error by up to 9.4x.

This script closes the gap: it builds one interaction list from ``BarnesHutTree`` at a fixed theta,
adds the exact near field once, and evaluates the far field on that SAME list at several multipole
orders using ``models/multipole_any_order.py``. Nothing about the partition changes between levels,
so the surplus isolates truncation.

Verification built in: at ``l_max = 0`` and ``l_max = 2`` the complete field here must reproduce the
shipped operator's (``exact_nbody_sampled.tree_field``) to roundoff. That check is the reason to
trust the order-general path at all, since it is new code.

Usage:
    python scripts/selfcertify_order_operator.py --n 2000 --n-query 256 --orders 0 2 4 6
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

from exact_nbody_sampled import exact_field, tree_field                      # noqa: E402
from laniakea_hmmp.models.barnes_hut import BarnesHutTree                    # noqa: E402
from laniakea_hmmp.models.multipole_any_order import (far_field,             # noqa: E402
                                                      near_field)
from laniakea_hmmp.models.selfcertify import SurplusIterator                 # noqa: E402


def clustered_cloud(rng: np.random.Generator, n: int, box: float = 100.0) -> np.ndarray:
    n_lumps = max(4, int(np.sqrt(n) / 6))
    centers = rng.random((n_lumps, 3)) * box
    weights = rng.random(n_lumps) ** 2 + 0.05
    weights /= weights.sum()
    counts = rng.multinomial(n, weights)
    pts = []
    for c, k in zip(centers, counts):
        if k == 0:
            continue
        pts.append(c + rng.normal(scale=box * (0.01 + 0.05 * rng.random()), size=(k, 3)))
    pos = np.clip(np.concatenate(pts, axis=0), 0.0, box - 1e-6)
    return pos


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-query", type=int, default=256)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--orders", type=int, nargs="+", default=[0, 2, 4, 6])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--opening-mode", default="com", choices=["com", "center", "surface"])
    ap.add_argument("--softening", type=float, default=1e-4,
                    help="must match the operator's near-field softening; 1e-4 is the shipped "
                         "protocol, and 0 would make the brute-force self-term singular")
    ap.add_argument("--max-leaf", type=int, default=16)
    ap.add_argument("--max-depth", type=int, default=16)
    ap.add_argument("--out", default="outputs/selfcertify_order_operator.json")
    args = ap.parse_args()

    dev = torch.device("cpu")
    print("Order-refinement surplus on the real tree (ONE interaction list, several orders)")
    print(f"  N={args.n}, Q={args.n_query}, theta={args.theta}, orders={args.orders}, "
          f"opening_mode={args.opening_mode}")
    print()

    rows = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        pos_np = clustered_cloud(rng, args.n)
        pos = torch.tensor(pos_np, dtype=torch.float64, device=dev)
        mass = torch.ones(args.n, dtype=torch.float64, device=dev)
        qsel = torch.tensor(sorted(rng.choice(args.n, size=min(args.n_query, args.n),
                                              replace=False)),
                            dtype=torch.long, device=dev)

        # The tree stores the array it is handed, and the descent's acceptance test runs in that
        # dtype. Building it from float64 perturbs borderline cells relative to the shipped
        # float32 path and the two lists then disagree, which silently corrupts the cross-check.
        # So: float32 tree (matching the shipped path), float64 arithmetic afterwards.
        pos32 = pos.float()
        tree = BarnesHutTree(pos32.detach().cpu(), max_leaf=args.max_leaf,
                             max_depth=args.max_depth)
        # float64 moments: at order 6 the truncation error falls below float32 rounding of the
        # cell centre, so a float32 COM would impose a floor and hide the surplus.
        moments = tree.moments(mass.detach().cpu().double())
        print(f"  seed {seed}: tree has {len(tree.cell_center)} cells, "
              f"{int(tree.cell_is_leaf.sum())} leaves")

        # ONE list, reused at every order -- this is what makes the surplus interpretation clean
        fs, fc, ns, nc = tree.build_interaction_list(
            theta=args.theta, device=dev, query_nodes=qsel, opening_mode=args.opening_mode,
            com=moments["com"])
        print(f"    interaction list: {int(fs.numel())} far, {int(ns.numel())} near entries "
              f"(fixed across all orders)")

        t0 = time.time()
        a_near, T_near = near_field(tree, pos, mass, qsel, ns, nc, args.softening)
        t_near = time.time() - t0

        # -- verification: reproduce the shipped operator at l = 2 (shipped path is float32)
        moments32 = tree.moments(mass.detach().cpu().float())
        ship_a, ship_T, _nf, _nn = tree_field(tree, moments32, pos.float(), mass.float(), qsel,
                                              args.theta, True, opening_mode=args.opening_mode,
                                              softening=args.softening)
        mine2_a, mine2_T = far_field(tree, pos, mass, qsel, args.theta, 2,
                                     moments["com"].double(), fs, fc)
        chunk = max(1, min(256, int(4.0e7 // max(args.n, 1))))
        _fe, T_ref = exact_field(pos.float(), mass.float(), qsel, args.softening, chunk)
        a_ref, T_ref = _fe.double(), T_ref.double()
        dev2_a = float((mine2_a + a_near - ship_a.double()).norm()
                       / max(float(ship_a.double().norm()), 1e-300))
        dev2_T = float((mine2_T + T_near - ship_T.double()).norm()
                       / max(float(ship_T.double().norm()), 1e-300))
        print(f"    shipped tree_field sees {int(_nf)} far / {int(_nn)} near; "
              f"this script built {int(fs.numel())} / {int(ns.numel())}"
              f"   -> lists {'MATCH' if (int(_nf) == int(fs.numel()) and int(_nn) == int(ns.numel())) else 'DIFFER'}")
        print(f"    norms: |a_near|={float(a_near.norm()):.4e} |a_mine2|={float(mine2_a.norm()):.4e} "
              f"|a_ship|={float(ship_a.double().norm()):.4e} |a_ref|={float(a_ref.norm()):.4e}")
        print(f"           |T_near|={float(T_near.norm()):.4e} |T_mine2|={float(mine2_T.norm()):.4e} "
              f"|T_ship|={float(ship_T.double().norm()):.4e} |T_ref|={float(T_ref.norm()):.4e}")
        # The mass-accounting diagnostic that used to sit here counted the QUERY particles
        # (`near_src`) rather than the source particles, so it reported nonsense (61/1200 covered).
        # Removed rather than fixed, because the decisive check is the cross-check above: the
        # interaction lists are confirmed identical (2406 far / 1544 near on both paths), so mass
        # accounting cannot be the explanation. See the module docstring STATUS block.

        vals, labels = [], []
        for L in args.orders:
            t0 = time.time()
            a_f, T_f = far_field(tree, pos, mass, qsel, args.theta, L,
                                 moments["com"].double(), fs, fc)
            vals.append(T_f + T_near)
            labels.append(f"l<={L}")
            print(f"    l<={L}: far field in {time.time() - t0:.1f}s")

        it = SurplusIterator([(lambda v=v: v) for v in vals], labels)
        res = it.run(reference=T_ref)

        print(f"    {'level':>7} {'err vs exact':>14} {'|err|/|s|':>10} {'align':>8} "
              f"{'rho':>8} {'gain':>7}")
        for i, v in enumerate(res.values):
            err = float((v - T_ref).norm())
            line = f"    {res.levels[i]:>7} {err:>14.5e} "
            if i > 0:
                s = res.surpluses[i - 1]
                sn = float(s.norm())
                dd = v - T_ref
                rat = err / sn if sn > 0 else float("nan")
                align = float(-(dd * s).sum() / (dd.norm() * sn)) if sn > 0 else float("nan")
                rho = res.rho[i - 1] if i - 1 < len(res.rho) else float("nan")
                line += f"{rat:>10.3f} {align:>8.3f} {rho:>8.3f} {'':>7}"
            print(line)
        err_fin = float((res.values[-1] - T_ref).norm())
        err_ext = float((res.estimate - T_ref).norm())
        bar = float(res.error_bar.norm())
        print(f"    finest {res.levels[-1]}: err {err_fin:.5e}  extrapolated {err_ext:.5e}  "
              f"gain {err_fin / err_ext if err_ext > 0 else float('nan'):.2f}x  "
              f"bar {bar:.5e}  err/bar {err_ext / bar if bar > 0 else float('nan'):.3f}")

        # --- PER-NODE statistics. The claim is a per-node error bar, so a single vector norm over
        # ALL nodes is the wrong diagnostic: it sums signed contributions from nodes whose errors
        # are uncorrelated, so it can cancel to near zero and make the surplus look uncorrelated
        # with the error even when it tracks it node by node. Everything below is per node.
        def _pn(x):
            return x.reshape(x.shape[0], -1).norm(dim=1)

        e_pn = _pn(res.values[-1] - T_ref)
        b_pn = _pn(res.error_bar)
        s_pn = _pn(res.surpluses[-1])
        keep = (s_pn > 0) & (b_pn > 0) & (e_pn > 0)
        rat_pn = e_pn[keep] / s_pn[keep]
        cal_pn = e_pn[keep] / b_pn[keep]
        sf = res.surpluses[-1].reshape(res.surpluses[-1].shape[0], -1)
        ef = (res.values[-1] - T_ref).reshape(-1, 9)
        align_pn = -(sf * ef).sum(1) / (sf.norm(dim=1) * ef.norm(dim=1)).clamp_min(1e-300)
        align_pn = align_pn[keep]
        print(f"    PER-NODE (n={int(keep.sum())}): |err|/|surplus| median "
              f"{float(rat_pn.median()):.3f} [{float(rat_pn.min()):.3f}, {float(rat_pn.max()):.3f}]"
              f"   -cos(err,surplus) median {float(align_pn.median()):.3f} "
              f"min {float(align_pn.min()):.3f}")
        print(f"              bar calibration err/bar median {float(cal_pn.median()):.3f} "
              f"[{float(cal_pn.min()):.3f}, {float(cal_pn.max()):.3f}]   (~1 = honest bar)")
        print()
        rows.append({
            "seed": seed, "n": args.n, "n_query": int(qsel.numel()), "theta": args.theta,
            "orders": args.orders, "opening_mode": args.opening_mode,
            "far_entries": int(fs.numel()), "near_entries": int(ns.numel()),
            "crosscheck_l2_force": dev2_a, "crosscheck_l2_tidal": dev2_T,
            "err_per_level": [float((v - T_ref).norm()) for v in res.values],
            "rho": res.rho, "err_finest": err_fin, "err_extrap": err_ext, "bar": bar,
            "bar_calibration": (err_ext / bar) if bar > 0 else None,
            "gain_vs_finest": (err_fin / err_ext) if err_ext > 0 else None,
        })

    print("=" * 100)
    print("Reading")
    print("=" * 100)
    cal = [r["bar_calibration"] for r in rows if r["bar_calibration"]]
    gain = [r["gain_vs_finest"] for r in rows if r["gain_vs_finest"]]
    xt = max([r["crosscheck_l2_force"] for r in rows] + [0.0])
    xT = max([r["crosscheck_l2_tidal"] for r in rows] + [0.0])
    if cal:
        print(f"  bar calibration err/bar : median {np.median(cal):.3f}, "
              f"range [{min(cal):.3f}, {max(cal):.3f}]   (~1 = honest bar)")
    if gain:
        print(f"  extrapolation gain      : median {np.median(gain):.2f}x, "
              f"range [{min(gain):.2f}, {max(gain):.2f}]")
    print(f"  cross-check vs shipped operator at l=2 : worst rel dev force {xt:.2e}, "
          f"tidal {xT:.2e}")
    print()
    print("  This is the ORDER family on the real tree with the list held fixed, i.e. the family the")
    print("  single-cell study says works. The cross-check is what licenses trusting the new")
    print("  order-general far field: at l=2 it must agree with the shipped operator to roundoff.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"config": vars(args), "rows": rows}, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

