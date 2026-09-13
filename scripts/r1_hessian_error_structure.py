"""R1': the *structure* of the Hessian error, and why mean-case statistics are the wrong object.

Both independent novelty checks for R1 and R2 converged on the same objection, from different
directions:

  * a sampler's step size is set by ``lambda_max`` of the preconditioned Hessian, not by an average;
  * the inexact-sampling bias theory (Dalalyan & Karagulyan, arXiv:1710.00095, Thm 4) needs a
    **uniform** bound ``delta`` on the gradient error, not a directional one.

Our E3 measurement is a *directional/aggregate* statistic: an amplification factor and a cosine
that read 1.000000. That is not a bound. So the question this script answers is: **how much larger is
the worst case than the mean case for this operator's second-derivative error, and does the error
have a structure that makes it land somewhere specific?**

Specifically it tests a structural claim the novelty check flagged as non-obvious and unverified:

    For a harmonic kernel the Hessian error is TRACELESS, Tr(dT) = 0, because both the exact tidal
    tensor and the monopole far field are traceless. If so, an inexact multipole Hessian cannot
    corrupt the trace (density-like) sector at all -- it perturbs only the shear, and in a
    hierarchical field the shear is what sets lambda_max. The error would then land on exactly the
    eigenvalue a sampler's step size depends on.

Also reported: the mean-vs-worst gap in the per-node error, and the same for the direction cosine.
If the gap is large, quoting the mean-case number is misleading and the worst case is cheap to get.

Run: python scripts/r1_hessian_error_structure.py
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
CACHE = os.path.join(REPO, "data_cache")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=os.path.join(CACHE, "synthetic_n200000.npz"))
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--n-query", type=int, default=1024)
    ap.add_argument("--thetas", type=float, nargs="+", default=[0.3, 0.5, 0.7, 0.9])
    ap.add_argument("--order", type=int, default=0, choices=[0, 1])
    ap.add_argument("--max-leaf", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/r1_hessian_error_structure.json")
    args = ap.parse_args()

    d = np.load(args.npz)
    pos_np = d["pos"][: args.n].astype(np.float32)
    mass_np = d["mass"][: args.n].astype(np.float32)
    pos = torch.from_numpy(pos_np)
    mass = torch.from_numpy(mass_np)
    rng = np.random.default_rng(args.seed)
    qsel = torch.from_numpy(np.sort(rng.choice(args.n, size=min(args.n_query, args.n),
                                              replace=False)))

    tree = BarnesHutTree(pos, max_leaf=args.max_leaf, max_depth=20)
    moments = tree.moments(mass)

    print(f"R1': structure of the second-derivative error  (N={args.n}, Q={int(qsel.numel())}, "
          f"p={args.order})")
    print()
    print(f"  {'theta':>6} | {'mean ||dT||':>12} {'max ||dT||':>12} {'max/mean':>9} | "
          f"{'Tr(dT) rel':>11} {'|Tr|/||dT||_F':>14} | {'mean cos':>9} {'min cos':>9} | "
          f"{'mean dlam':>10} {'max dlam':>10}")
    print("-" * 128)

    rows = []
    fe, te = exact_field(pos, mass, qsel, 1e-4, 256)
    tr_te = te.diagonal(dim1=-2, dim2=-1).sum(-1)
    print(f"  [reference] exact tidal tensor: max |Tr T_exact| / ||T_exact||_F = "
          f"{float(tr_te.abs().max() / te.norm()):.3e}  (traceless to round-off, as expected)")
    print()

    for theta in args.thetas:
        use_quad = bool(args.order)
        _f, t_op, _nf, _nn = tree_field(tree, moments, pos, mass, qsel, theta, use_quad,
                                        opening_mode="com")
        dT = t_op - te
        per_node = dT.flatten(1).norm(dim=-1)
        mean_e = float(per_node.mean())
        max_e = float(per_node.max())

        tr_dT = dT.diagonal(dim1=-2, dim2=-1).sum(-1)
        tr_rel = float(tr_dT.abs().max() / te.flatten(1).norm(dim=-1).max())
        tr_frac = float(tr_dT.norm() / dT.norm())

        # direction cosine per node: the mean-case statistic E3 quotes
        a = t_op.flatten(1)
        b = te.flatten(1)
        cos_node = (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1)).clamp_min(1e-30)

        # the eigenvalue that sets a sampler's step size
        lam_op = torch.linalg.eigvalsh(t_op)
        lam_ex = torch.linalg.eigvalsh(te)
        la_op = lam_op[:, -1]                      # largest eigenvalue
        la_ex = lam_ex[:, -1]
        dlam = (la_op - la_ex).abs()
        dlam_rel = dlam / la_ex.abs().clamp_min(1e-30)

        print(f"  {theta:>6.2f} | {mean_e:>12.4e} {max_e:>12.4e} {max_e/max(mean_e,1e-30):>9.1f} | "
              f"{tr_rel:>11.3e} {tr_frac:>14.3e} | {float(cos_node.mean()):>9.6f} "
              f"{float(cos_node.min()):>9.6f} | {float(dlam_rel.mean()):>10.3e} "
              f"{float(dlam_rel.max()):>10.3e}")

        rows.append({"theta": theta, "order": args.order,
                     "mean_abs_err": mean_e, "max_abs_err": max_e,
                     "worst_over_mean": max_e / max(mean_e, 1e-30),
                     "tr_dT_over_max_T": tr_rel, "tr_dT_norm_fraction": tr_frac,
                     "cos_mean": float(cos_node.mean()), "cos_min": float(cos_node.min()),
                     "dlam_rel_mean": float(dlam_rel.mean()),
                     "dlam_rel_max": float(dlam_rel.max())})

    print()
    print("=" * 128)
    print("Reading")
    print("=" * 128)
    wm = [r["worst_over_mean"] for r in rows]
    print(f"  worst/mean per-node second-derivative error: {min(wm):.1f}x .. {max(wm):.1f}x")
    print(f"  -> a mean-case statistic understates the worst node by that factor; a sampler's step")
    print(f"     size is set by the worst case, not the mean.")
    print()
    trf = max(r["tr_dT_norm_fraction"] for r in rows)
    print(f"  Tr(dT) carries at most {trf:.3e} of ||dT||_F")
    if trf < 1e-4:
        print("  -> CONFIRMED at round-off: the second-derivative error is TRACELESS. Both the exact")
        print("     tidal tensor and the monopole far field are traceless, so their difference is too.")
        print("     Consequence: an inexact multipole Hessian cannot corrupt the trace (density-like)")
        print("     sector at all; every bit of the error is shear. In a hierarchical field the shear")
        print("     is what sets lambda_max -- i.e. the error lands on the eigenvalue that determines")
        print("     a sampler's step size, which is the opposite of reassuring.")
    else:
        print("  -> NOT traceless at this level; the structural claim does not hold as stated.")
    print()
    cm = [r["cos_min"] for r in rows]
    print(f"  direction cosine: mean {rows[0]['cos_mean']:.6f}, worst node {min(cm):.6f}")
    print(f"  -> quote the worst node, not the mean. The mean is what E3 reports.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"n": args.n, "n_query": int(qsel.numel()), "order": args.order,
                   "thetas": args.thetas, "rows": rows}, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
