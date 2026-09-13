"""Does the second-derivative BOUND hold at scale, on real cells and sampled query nodes?

What this closes
----------------
The bound in Appendix ``app:secondorder`` is verified on synthetic SINGLE cells
(``scripts/error_law_bound.py``: no violation, but 11-48x loose), and the surplus was run on a real
tree at N=1200 (``scripts/selfcertify_order_operator.py``). Neither is the statement the paper needs,
which is: **on the actual admitted cells of a large tree, is the bound still an upper bound, and by
how much?** This script answers that, at whatever N the input file provides, using sampled query
nodes so the brute-force reference stays affordable (the same trick as
``scripts/exact_nbody_sampled.py``).

Everything it needs already exists and is verified elsewhere:
  * the bound and its exact constants -- ``scripts/error_law_bound.py`` (``hess_const``,
    ``harmonic_norms``);
  * the order-general complete operator  -- ``models/multipole_any_order.py`` (cross-checked against
    the shipped operator to 5.5e-05, the float32 limit of the shipped path);
  * the brute-force reference            -- ``scripts/exact_nbody_sampled.py``.

Per query node it reports both sides of the inequality:
    bound_i  = sum over cells admitted by i, over omitted orders l > L,
               of Lambda_l * ||F_l||_cell * r_ic^{-(l+3)}
    meas_i   = || T_hat^{(L)}_i - T^{exact}_i ||_F
and the ratio bound_i / meas_i, which must be >= 1 everywhere. Note ``||F_l||`` is a property of the
CELL, not of the query, so it is computed once per distinct cell and reused -- that is what makes this
affordable at scale.

Reported honestly: the ratio distribution, the worst (smallest) ratio, whether anything is violated,
the tail share of the bound, and the cost. A violated bound at scale is a defect in the constants and
must be recorded as such rather than smoothed.

Usage:
    python scripts/error_law_bound_sampled.py --npz data_cache/camels_2M3.npz --n 200000 \
        --n-query 2048 --theta 0.5 --l-max 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

# NOTE: deliberately NO torch.set_default_dtype(torch.float64) here. Setting it globally makes every
# torch.zeros() in the repository inherit float64 while several functions pin their source arrays to
# float32, which is a dtype clash waiting to happen -- it broke `tree_field` on first use from this
# script. Everything below asks for float64 explicitly instead.

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from error_law_bound import L_MAX_TERMS, hess_const                       # noqa: E402
from exact_nbody_sampled import exact_field, tree_field                     # noqa: E402
from laniakea_hmmp.models.barnes_hut import BarnesHutTree                  # noqa: E402
from laniakea_hmmp.models.multipole_any_order import complete_field        # noqa: E402

try:  # scipy >= 1.15
    from scipy.special import sph_harm_y as _Y
except ImportError:  # older scipy
    from scipy.special import sph_harm as _sph

    def _Y(l, m, theta, phi):
        return _sph(m, l, phi, theta)


# p-norms on the per-node tidal tensor
def _pn(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], -1).norm(dim=1)


def cell_extent(tree, pos64, mass64, com64, cells):
    """Per distinct cell: total mass, a = max|y| about the COM, and the cell size. NO harmonics.

    Split out from cell_norms_and_extent because the convergence audit only needs these, and they are
    O(n) per cell while the harmonic norms cost ~625 scipy passes over every particle. The audit
    decides whether the bound is even applicable, so it must not sit behind a 16-minute computation.
    """
    uniq, inv = np.unique(np.asarray(cells, dtype=np.int64), return_inverse=True)
    U = int(uniq.size)
    Mtot = np.zeros(U)
    amax = np.zeros(U)
    for k, cell in enumerate(uniq):
        pids = np.asarray(tree._node_particles[int(cell)])
        if pids.size == 0:
            continue
        m = mass64[pids]
        rel = pos64[pids] - com64[int(cell)]
        Mtot[k] = float(m.sum())
        amax[k] = float(np.linalg.norm(rel, axis=1).max())
    size_u = np.asarray(tree.cell_size, dtype=np.float64)[uniq]
    return uniq, inv, Mtot, amax, size_u


def cell_harmonic_norms(tree, pos64, mass64, com64, uniq, terms):
    """Per distinct cell: ||F_l|| for l = 0..terms, total mass, and a = max|y_b|.

    Fully vectorised over particles, with one segmentation per order. The first version looped over
    cells in Python and called ``error_law_bound.harmonic_norms`` per cell, which is ~2400 scipy
    calls per cell: measured at 39.6 s for 887 cells and 128 query nodes, and hopeless at the 10^5 to
    10^6 cells a 2.3M tree has. Here every cell is expanded once into a flat row array, each order is
    one vectorised pass over those rows, and the per-cell sums are segment sums (``np.bincount``).

    ``terms`` is the highest order evaluated from the particles. Orders above it fall back to the
    isotropic ``M a^l`` tail in the caller, which is valid but looser, so lowering it trades accuracy
    of the bound for time -- and for cells whose a/r approaches 1 the series needs many terms, so do
    check the reported tail share.
    """
    uniq = np.asarray(uniq, dtype=np.int64)
    U = int(uniq.size)
    if U == 0:
        return np.zeros((0, terms + 1))

    counts = np.array([tree._node_particles[int(u)].size for u in uniq], dtype=np.int64)
    pid = np.concatenate([tree._node_particles[int(u)] for u in uniq])
    owner = np.repeat(np.arange(U), counts)
    com_u = com64[uniq]
    rel = pos64[pid] - com_u[owner]
    ylen = np.linalg.norm(rel, axis=1)
    safe = np.maximum(ylen, 1e-300)
    m = mass64[pid]

    theta = np.arccos(np.clip(rel[:, 2] / safe, -1.0, 1.0))
    phi = np.arctan2(rel[:, 1], rel[:, 0])

    norms = np.zeros((U, terms + 1))
    for l in range(terms + 1):
        w = m * safe ** l
        tot = np.zeros(U)
        for mm in range(0, l + 1):
            y = _Y(l, mm, theta, phi)
            comps = [y.real] if mm == 0 else [np.sqrt(2.0) * y.real, np.sqrt(2.0) * y.imag]
            for comp in comps:
                mlm = np.bincount(owner, weights=w * comp, minlength=U)
                tot += mlm ** 2
        norms[:, l] = np.sqrt(4.0 * np.pi * tot)
    return norms


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--n", type=int, default=200000, help="particles to subsample (0 = all)")
    ap.add_argument("--n-query", type=int, default=2048)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--l-max", type=int, default=2, help="retained multipole order L")
    ap.add_argument("--opening-mode", default="com", choices=["com", "center", "surface"])
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--query-seed", type=int, default=1234)
    ap.add_argument("--max-leaf", type=int, default=16)
    ap.add_argument("--max-depth", type=int, default=24)
    ap.add_argument("--terms", type=int, default=L_MAX_TERMS,
                    help="highest order evaluated exactly from the particles; orders above it use "
                         "the isotropic M a^l tail, which is valid but looser. MEASURED CONVERGENCE "
                         "on the synthetic cloud: terms=8 gives 205.88x, terms=16 gives 183.39x and "
                         "terms>=24 reproduces the full terms=48 answer (183.24x) exactly, at 7.2 s "
                         "instead of 18.3 s. So 16-24 is the operating point; lower it further only "
                         "if the reported tail share stays negligible.")
    ap.add_argument("--general-operator", action="store_true",
                    help="force the order-general operator for the measured side even at l<=2; "
                         "only needed to cross-check the shipped path, and much slower at scale")
    ap.add_argument("--tail-l", type=int, default=200,
                    help="orders summed in the isotropic tail bound beyond --terms")
    ap.add_argument("--device", default="cpu",
                    help="device for the FIELD evaluations (the tree and the bound arithmetic stay "
                         "on CPU). The brute-force reference is O(QN), so at 2.3M on CPU it is the "
                         "dominant cost and the whole run is opaque for ~20 minutes; on cuda the "
                         "same run is a couple of minutes.")
    ap.add_argument("--field-dtype", default="float32", choices=["float32", "float64"],
                    help="dtype for the MEASURED side. tree_field pins nothing and follows its "
                         "inputs, so float64 gives a precision-clean remainder. The audit ruled out "
                         "non-convergent cells as the cause of the 2/2048 violations at 2.3M, so the "
                         "next candidate is that the near field cancels only to float32 precision "
                         "when operator and reference sum it differently.")
    ap.add_argument("--audit-only", action="store_true",
                    help="run the convergence audit (a/r and a/size over every admitted cell) and "
                         "stop. This is what decides whether the bound is applicable at all, and it "
                         "does not need the harmonic norms, so it takes seconds rather than minutes. "
                         "USE THIS FIRST when a bound run reports a violation.")
    ap.add_argument("--out", default="outputs/error_law_bound_sampled.json")
    args = ap.parse_args()

    dev = torch.device(args.device)
    data = np.load(args.npz, allow_pickle=True)
    n_tot = data["pos"].shape[0]
    rows = []

    print("Second-derivative bound at scale, on real admitted cells and sampled query nodes", flush=True)
    print(f"  file {args.npz}  ({n_tot} particles available)", flush=True)
    print(f"  theta={args.theta}  retained L={args.l_max}  opening_mode={args.opening_mode}  "
          f"Q={args.n_query}  terms={args.terms}  field device={dev}", flush=True)
    print()

    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        take = n_tot if args.n in (0, None) else min(args.n, n_tot)
        sel = np.sort(rng.choice(n_tot, size=take, replace=False))
        pos64 = data["pos"][sel].astype(np.float64)
        mass64 = data["mass"][sel].astype(np.float64)
        n = pos64.shape[0]
        qrng = np.random.default_rng(args.query_seed + seed)
        qsel = np.sort(qrng.choice(n, size=min(args.n_query, n), replace=False))

        pos32 = torch.from_numpy(pos64.astype(np.float32)).to(dev)
        mass32 = torch.from_numpy(mass64.astype(np.float32)).to(dev)
        _fd = np.float32 if args.field_dtype == "float32" else np.float64
        posf = torch.from_numpy(pos64.astype(_fd)).to(dev)
        massf = torch.from_numpy(mass64.astype(_fd)).to(dev)
        pos = torch.from_numpy(pos64).to(dev)
        mass = torch.from_numpy(mass64).to(dev)
        q = torch.from_numpy(qsel.astype(np.int64)).to(dev)

        t0 = time.time()
        # the tree is numpy-backed, so it is built from the CPU copies regardless of --device
        tree = BarnesHutTree(torch.from_numpy(pos64.astype(np.float32)), max_leaf=args.max_leaf,
                             max_depth=args.max_depth)
        moments = tree.moments(torch.from_numpy(mass64.astype(_fd)))
        moments64 = {"com": tree.moments(torch.from_numpy(mass64.astype(_fd)))["com"].double()}
        t_tree = time.time() - t0
        print(f"  seed {seed}: N={n}, {len(tree.cell_center)} cells, tree built in {t_tree:.1f}s",
              flush=True)

        fs, fc, ns, nc = tree.build_interaction_list(
            theta=args.theta, device=dev, query_nodes=q, opening_mode=args.opening_mode,
            com=moments64["com"])
        print(f"  seed {seed}: N={n}, {len(tree.cell_center)} cells, "
              f"{int(fs.numel())} far / {int(ns.numel())} near entries  ({t_tree:.1f}s tree)",
              flush=True)

        # ---- measured remainder of the complete operator at order L, vs brute force
        # Use the SHIPPED operator whenever it can express the order asked for. The order-general
        # path expands every accepted cell to its particles per interaction and differentiates that
        # by autograd, which is fine on a synthetic cell and hopeless at scale: at N=50000 the
        # measure step had not finished in 600 s, while the shipped l<=2 path is the same code the
        # paper's 2.3M sampled validation already uses. The remainder at theta=0.5 is ~1e-4
        # relative, far above float32 rounding, so the shipped path is adequate here.
        t0 = time.time()
        if args.l_max <= 2 and not args.general_operator:
            _a32, T32, _nf, _nn = tree_field(tree, moments, posf, massf, q, args.theta,
                                             args.l_max == 2,
                                             opening_mode=args.opening_mode,
                                             softening=args.softening)
            T_op = T32.double()
            op_path = "shipped"
        else:
            _a_op, T_op = complete_field(tree, pos, mass, q, args.theta, args.l_max, moments64,
                                         opening_mode=args.opening_mode,
                                         softening=args.softening)
            op_path = "order-general"
        chunk = max(1, min(256, int(4.0e7 // max(n, 1))))
        print(f"    operator ({op_path}) done in {time.time() - t0:.1f}s; "
              f"brute-force reference chunked at {chunk} queries", flush=True)
        _a_ex, T_ex = exact_field(posf, massf, q, args.softening, chunk)
        T_ex = T_ex.double()
        # .cpu() is required: with --device cuda these tensors live on the GPU and numpy() refuses.
        meas = _pn(T_op - T_ex).detach().cpu().numpy()
        t_meas = time.time() - t0
        print(f"    measured remainder ready ({t_meas:.1f}s)", flush=True)

        # ---- geometry setup. Cheap, and both the audit and the bound need it.
        t0 = time.time()
        com64 = moments64["com"].numpy()
        fs_cpu = fs.detach().cpu() if torch.is_tensor(fs) else fs
        fc_cpu = fc.detach().cpu() if torch.is_tensor(fc) else fc
        s_idx = fs_cpu.numpy().astype(np.int64)
        c_idx = fc_cpu.numpy().astype(np.int64)
        d = pos64[s_idx] - com64[c_idx]
        r = np.linalg.norm(d, axis=1)
        slot = np.full(n, -1, dtype=np.int64)
        slot[qsel] = np.arange(qsel.size)

        # ---- CONVERGENCE AUDIT, checked BEFORE the bound is believed and before the expensive
        # harmonic pass. The bound assumes r > a, where a is the distance from the expansion centre
        # (the cell COM) to the farthest particle. If an admitted cell has r <= a the Laplace series
        # does not converge and no constant can rescue the bound. It also checks the D8 invariant
        # a <= sqrt(3)*size, which is the premise of the closed-form safety line in sec:criteria.
        uniq, inv, Mtot, amax, size_u = cell_extent(tree, pos64, mass64, com64, fc_cpu.numpy())
        u_idx = inv
        a_entry = amax[inv]
        size_entry = size_u[inv]
        ar = a_entry / np.maximum(r, 1e-300)
        asz = a_entry / np.maximum(size_entry, 1e-300)
        n_nonconvergent = int((a_entry >= r).sum())
        print(f"    CONVERGENCE AUDIT over {a_entry.size} far interactions:", flush=True)
        print(f"      max a/r    = {ar.max():.5f}   (the bound needs this < 1)", flush=True)
        print(f"      max a/size = {asz.max():.5f}   (D8 invariant needs this <= sqrt(3) = 1.73205)",
              flush=True)
        print(f"      interactions with a >= r : {n_nonconvergent}", flush=True)
        worst = int(np.argmax(asz))
        print(f"      worst cell: index {int(uniq[inv[worst]])} with a/size = {asz[worst]:.5f}, "
              f"a/r = {ar[worst]:.5f}, a = {a_entry[worst]:.5f}, size = {size_entry[worst]:.5f}",
              flush=True)
        if args.audit_only:
            os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump({"config": vars(args), "audit": {
                    "n": int(n), "far_entries": int(a_entry.size),
                    "cells": int(len(tree.cell_center)),
                    "max_a_over_r": float(ar.max()),
                    "max_a_over_size": float(asz.max()),
                    "n_nonconvergent": n_nonconvergent,
                    "worst_cell": int(uniq[inv[worst]]),
                }}, fh, indent=2)
            print(f"\nwrote {args.out} (audit only)", flush=True)
            return 1 if n_nonconvergent else 0

        # ---- the harmonic norms: the expensive pass, reached only when the bound will be evaluated
        t1 = time.time()
        norms = cell_harmonic_norms(tree, pos64, mass64, com64, uniq, args.terms)
        print(f"    cell harmonic norms for {len(uniq)} distinct cells "
              f"({time.time() - t1:.1f}s)", flush=True)

        # ---- the bound, summed over the cells admitted by each query
        ls = np.arange(args.l_max + 1, args.terms + 1)
        lam = np.array([hess_const(int(l)) for l in ls])
        coef = lam[None, :] / r[:, None] ** (ls + 3)[None, :]
        b_term = (norms[u_idx][:, args.l_max + 1:] * coef).sum(1)

        ls_t = np.arange(args.terms + 1, args.tail_l + 1)
        lam_t = np.array([hess_const(int(l)) for l in ls_t])
        t_ratio = np.minimum(amax[u_idx] / r, 0.999)
        b_tail = Mtot[u_idx] * (lam_t[None, :]
                                * t_ratio[:, None] ** ls_t[None, :]).sum(1) / r ** 3

        bq = np.zeros(qsel.size)
        np.add.at(bq, slot[s_idx], b_term + b_tail)
        t_bound = time.time() - t0

        ratio = np.divide(bq, meas, out=np.full_like(bq, np.inf), where=meas > 0)
        finite = np.isfinite(ratio)
        violate = int((ratio < 1.0).sum())
        tail_share = float((b_tail.sum()) / max((b_term + b_tail).sum(), 1e-300))

        print(f"    measured remainder: median {np.median(meas):.4e}  max {meas.max():.4e}")
        print(f"    bound             : median {np.median(bq):.4e}  min  {bq.min():.4e}   "
              f"(tail share {tail_share:.2%})")
        print(f"    bound/measured    : median {np.median(ratio[finite]):.2f}  "
              f"min {ratio[finite].min():.2f}  max {ratio[finite].max():.2f}")
        print(f"    VIOLATIONS (ratio < 1): {violate} / {qsel.size}"
              f"{'   <-- BOUND IS NOT A BOUND HERE' if violate else ''}")
        print(f"    time: measure {t_meas:.1f}s, bound {t_bound:.1f}s")
        print()

        rows.append({
            "seed": seed, "npz": args.npz, "n": int(n), "n_query": int(qsel.size),
            "theta": args.theta, "l_max": args.l_max, "opening_mode": args.opening_mode,
            "far_entries": int(fs.numel()), "near_entries": int(ns.numel()),
            "cells": int(len(tree.cell_center)),
            "measured_median": float(np.median(meas)), "measured_max": float(meas.max()),
            "bound_median": float(np.median(bq)), "bound_min": float(bq.min()),
            "ratio_median": float(np.median(ratio[finite])) if finite.any() else None,
            "ratio_min": float(ratio[finite].min()) if finite.any() else None,
            "ratio_max": float(ratio[finite].max()) if finite.any() else None,
            "violations": violate,
            "max_a_over_r": float(ar.max()),
            "max_a_over_size": float(asz.max()),
            "n_nonconvergent": n_nonconvergent,
            "tail_share": tail_share,
            "time_measure_s": t_meas, "time_bound_s": t_bound,
        })

    tot_v = sum(r["violations"] for r in rows)
    print("=" * 100)
    print("Reading")
    print("=" * 100)
    if rows:
        print(f"  bound/measured median across arms : "
              f"{np.median([r['ratio_median'] for r in rows if r['ratio_median']]):.2f}")
        print(f"  tightest ratio anywhere           : "
              f"{min(r['ratio_min'] for r in rows if r['ratio_min'] is not None):.2f}")
        print(f"  total violations                  : {tot_v}")
    print()
    if tot_v:
        print("  *** The bound is violated on real cells. The constants in Appendix app:secondorder")
        print("  *** are wrong for this cell population, or a cell was admitted for which the")
        print("  *** Laplace expansion does not converge (r <= a). Either way this is a defect and")
        print("  *** must be recorded, not smoothed. Check the offending cells' a/r first.")
    else:
        print("  The bound holds on every sampled query node. The reported ratio is its looseness,")
        print("  which is the number the paper should quote for the scaled test -- expect it to be")
        print("  worse than the 11-48x seen on synthetic single cells, since real admitted cells")
        print("  are flatter and more asymmetric.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"config": vars(args), "rows": rows}, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 1 if tot_v else 0


if __name__ == "__main__":
    raise SystemExit(main())
