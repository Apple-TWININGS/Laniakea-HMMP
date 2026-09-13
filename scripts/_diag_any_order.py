"""Localise the order-general far-field discrepancy by isolating near and far.

The failure to explain (see the STATUS block of models/multipole_any_order.py):

    interaction lists      MATCH (2406 far / 1544 near)
    force  rel deviation   2.27e-01
    |a_near| = 1.312e2   |a_mine(l<=2)| = 2.92e-1   |a_ship| = 1.507e2
    |T_near| = 1.497e3   |T_mine(l<=2)| = 1.15e-2   |T_ship| = 1.496e3

Isolation trick: the acceptance test is ``size/dist < theta``, so with ``theta`` tiny NOTHING is
accepted and every leaf is direct-summed -- both the shipped operator and this repository's near
field then return a PURE near field. That splits the problem in two with no new code:

  * if pure-near agrees, the near assembly here is fine and the fault is in the far field;
  * if pure-near disagrees, the near assembly is the fault and the far field is untested.

Run:  python scripts/_diag_any_order.py --n 800 --n-query 32
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))

from exact_nbody_sampled import exact_field, tree_field                    # noqa: E402
from laniakea_hmmp.models.barnes_hut import BarnesHutTree                  # noqa: E402
from laniakea_hmmp.models.multipole_any_order import far_field, near_field  # noqa: E402


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).norm() / max(float(b.norm()), 1e-300))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--n-query", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--max-leaf", type=int, default=16)
    ap.add_argument("--max-depth", type=int, default=16)
    args = ap.parse_args()

    dev = torch.device("cpu")
    rng = np.random.default_rng(args.seed)
    box = 100.0
    pos_np = rng.random((args.n, 3)) * box
    pos = torch.tensor(pos_np, dtype=torch.float64)
    mass = torch.ones(args.n, dtype=torch.float64)
    qsel = torch.tensor(sorted(rng.choice(args.n, size=args.n_query, replace=False)),
                        dtype=torch.long)

    tree = BarnesHutTree(pos.float().detach().cpu(), max_leaf=args.max_leaf,
                         max_depth=args.max_depth)
    moments = tree.moments(mass.detach().cpu().double())
    moments32 = tree.moments(mass.detach().cpu().float())

    fe_a, fe_T = exact_field(pos.float(), mass.float(), qsel, args.softening,
                             max(1, min(256, int(4.0e7 // args.n))))
    a_ref, T_ref = fe_a.double(), fe_T.double()

    # ---- 1. PURE NEAR: theta tiny => nothing accepted => every leaf direct-summed
    th_near = 1e-6
    fs, fc, ns, nc = tree.build_interaction_list(
        theta=th_near, device=dev, query_nodes=qsel, opening_mode="com", com=moments["com"])
    a_near_mine, T_near_mine = near_field(tree, pos, mass, qsel, ns, nc, args.softening)
    s_a, s_T, nf, nn = tree_field(tree, moments32, pos.float(), mass.float(), qsel, th_near,
                                  True, opening_mode="com", softening=args.softening)
    print("=== PURE NEAR (theta = 1e-6; nothing accepted) ===")
    print(f"  list: {int(fs.numel())} far / {int(ns.numel())} near   "
          f"(shipped sees {int(nf)} / {int(nn)})")
    print(f"  near_field  vs shipped near-only : force {rel(a_near_mine, s_a.double()):.3e}   "
          f"tidal {rel(T_near_mine, s_T.double()):.3e}")
    print(f"  near_field  vs brute force       : force {rel(a_near_mine, a_ref):.3e}   "
          f"tidal {rel(T_near_mine, T_ref):.3e}")
    print(f"  shipped     vs brute force       : force {rel(s_a.double(), a_ref):.3e}   "
          f"tidal {rel(s_T.double(), T_ref):.3e}")
    print(f"  norms: |a_near_mine|={float(a_near_mine.norm()):.5e}  "
          f"|a_ship|={float(s_a.double().norm()):.5e}  |a_ref|={float(a_ref.norm()):.5e}")

    # ---- 2. PURE FAR: compare only the accepted-cell monopole against a naive sum
    th = 0.5
    fs, fc, ns, nc = tree.build_interaction_list(
        theta=th, device=dev, query_nodes=qsel, opening_mode="com", com=moments["com"])
    a_f0, T_f0 = far_field(tree, pos, mass, qsel, th, 0, moments["com"], fs, fc)
    # naive monopole over the SAME accepted cells, written out longhand
    n_q = qsel.numel()
    a_naive = torch.zeros(n_q, 3, dtype=torch.float64)
    for k in range(int(fs.numel())):
        qi = int(fs[k]); ci = int(fc[k])
        pids = np.asarray(tree._node_particles[ci])
        m_tot = float(mass[pids].sum())
        com = moments["com"].double()[ci]
        dd = pos[qi].double() - com
        r = float(dd.norm())
        a_naive[list(qsel.tolist()).index(qi)] += -m_tot * dd / r ** 3
    print()
    print("=== PURE FAR at l = 0, same list, vs longhand monopole ===")
    print(f"  far_field vs longhand : force {rel(a_f0, a_naive):.3e}")
    print(f"  norms: |a_far_mine|={float(a_f0.norm()):.5e}  |a_naive|={float(a_naive.norm()):.5e}")

    # ---- 3. complete at theta=0.5, per-query breakdown
    a_f2, T_f2 = far_field(tree, pos, mass, qsel, th, 2, moments["com"], fs, fc)
    a_n, T_n = near_field(tree, pos, mass, qsel, ns, nc, args.softening)
    comp_a, comp_T = a_f2 + a_n, T_f2 + T_n
    print()
    print("=== COMPLETE at theta = 0.5 ===")
    print(f"  complete vs brute force : force {rel(comp_a, a_ref):.3e}   tidal {rel(comp_T, T_ref):.3e}")
    print(f"  near-only vs brute      : force {rel(a_n, a_ref):.3e}   tidal {rel(T_n, T_ref):.3e}")
    print(f"  far-only  vs (ref-near) : force {rel(a_f2, a_ref - a_n):.3e}   "
          f"tidal {rel(T_f2, T_ref - T_n):.3e}")
    print()
    print("  Reading: if pure-near matches to roundoff and pure-far matches to roundoff, but the")
    print("  complete field does not, the bug is in how the two are combined or in the fact that")
    print("  near and far are built from DIFFERENT interaction lists.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
