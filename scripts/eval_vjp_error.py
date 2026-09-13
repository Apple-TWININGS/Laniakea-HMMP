#!/usr/bin/env python
"""E3 -- the error in the gradient that field-level inference actually uses.

Why this is a cosmology measurement and not an ML abstraction
------------------------------------------------------------
Reconstructing the initial conditions from a present-day field (BORG and the rest of the
field-level-inference literature) means differentiating through the gravity solver: you ask how a
change in the initial particle positions would change a scalar summary L of the final field. That
gradient is a vector-Jacobian product through the force operator, and the Jacobian of the force is
the tidal tensor. So the question "how accurate is the operator's second derivative?" and the
question "how accurate is the gradient used for reconstruction?" are the same question -- and the
paper sells differentiability without ever having measured the second one.

What is measured
----------------
A scalar with a cosmological reading, the **density-weighted tidal energy**

    L(w) = sum_i w_i * ||T_i||_F^2 ,      w_i = 1 (unweighted) or the k-NN local density

i.e. how much tidal shear sits in the nodes, and how much of it sits in the *dense* nodes -- the
environments where galaxies form. Then

    g = dL/dx          through the exact field        (the reference)
    g_hat = dL/dx      through the HMMP operator      (p=0 / p=1)

and the question is how the error in g relates to the error in T, because a VJP contracts the
per-node Jacobians with an adjoint vector and *sums*: coherent addition can amplify the gradient
error far above the per-node tidal error, or cancel it. That ratio is the result -- the paper's
per-node tidal error says nothing about it either way.

    python scripts/eval_vjp_error.py --npz data_cache/camels_2M3.npz --n 100000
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
    """k-th-nearest-neighbour density proxy, k / r_k^3, self excluded."""
    out = torch.empty(query.numel(), dtype=pos.dtype)
    for s in range(0, query.numel(), chunk):
        e = min(s + chunk, query.numel())
        qi = query[s:e]
        d = torch.cdist(pos[qi], pos)
        rows = torch.arange(e - s)
        d[rows, qi] = float("inf")
        r_k = d.kthvalue(k, dim=1).values
        out[s:e] = k / r_k.clamp_min(1e-12) ** 3
    return out


def scalar_loss(tidal: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """Density-weighted tidal energy: sum_i w_i ||T_i||_F^2."""
    per_node = (tidal * tidal).sum(dim=(-2, -1))
    return (weights * per_node).sum()


def vjp(approx_fn, pos, qsel, weights):
    """dL/dpos_leaf through a field evaluated at the query nodes."""
    p = pos.detach().clone().requires_grad_(True)
    _f, T = approx_fn(p)
    L = scalar_loss(T, weights)
    g, = torch.autograd.grad(L, p)
    return float(L.item()), g.detach(), T.detach()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--n-query", type=int, default=128)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--knn", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-leaf", type=int, default=8)
    ap.add_argument("--max-depth", type=int, default=20)
    ap.add_argument("--size-pad", type=float, default=1.05)
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--opening-mode", default="com", choices=["center", "surface", "com"],
                    help="Barnes-Hut acceptance test. 'com' (distance to the cell centre of mass) "
                         "is the published criterion and the default here; 'center' measures to "
                         "the geometric cell centre. See docs/PROVENANCE.md, section 3.5.")
    ap.add_argument("--legacy-geometry", action="store_true",
                    help="reproduce the pre-D8 tree construction")
    ap.add_argument("--legacy-mean-root", action="store_true",
                    help="with --legacy-geometry, also centre the root on the positional mean")
    ap.add_argument("--out", default="outputs/vjp_error.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = np.load(args.npz, allow_pickle=True)
    n_tot = data["pos"].shape[0]
    n = min(args.n, n_tot)
    sel = np.sort(rng.choice(n_tot, size=n, replace=False)) if n_tot > n else np.arange(n_tot)
    pos = torch.from_numpy(data["pos"][sel].astype(np.float32))
    mass = torch.from_numpy(data["mass"][sel].astype(np.float32))
    center = pos.mean(0).detach()
    size = float((pos.max(0).values - pos.min(0).values).max().item())
    # Bounding-box root and octant centres (defects D8a/D8b fixed); ``size_pad`` now pads the
    # root directly. ``--legacy-geometry`` reproduces the pre-fix construction.
    tree = BarnesHutTree(pos,
                         center=center if args.legacy_mean_root else None,
                         size=size, max_leaf=args.max_leaf, max_depth=args.max_depth,
                         pad=args.size_pad, legacy_geometry=args.legacy_geometry)
    moments = tree.moments(mass)

    qsel = torch.from_numpy(np.sort(rng.choice(n, size=min(args.n_query, n), replace=False)))
    density = knn_density(pos, qsel, k=args.knn)
    w_dense = density / density.mean()          # normalised, so the two losses are comparable
    w_flat = torch.ones_like(density)

    chunk = max(1, int(2.0e6 // max(n, 1)))
    rows = []
    print(f"[camels] n={n} Q={int(qsel.numel())} theta={args.theta} max_leaf={args.max_leaf} "
          f"exact chunk={chunk}")
    print(f"{'weighting':>10} {'p':>2} | {'L (exact)':>12} {'rel err L':>10} | "
          f"{'grad rel err':>13} {'grad cosine':>12} | {'node tidal err':>15} {'amp factor':>11}")

    for wname, w in (("flat", w_flat), ("density", w_dense)):
        # the reference: the exact field, differentiated the same way
        def exact_fn(p, _w=w):
            f, T = exact_field(p, mass, qsel, args.softening, chunk)
            return f, T
        L_ex, g_ex, T_ex = vjp(exact_fn, pos, qsel, w)

        # Per-node tidal error of the operator at the same nodes, computed **per multipole
        # order** so that the amplification below compares like with like. (Computing it once at
        # p=0 and reusing it for p=1 divides the p=1 gradient error by the p=0 tensor error,
        # which is not the quantity the amplification is supposed to be.) TWO weightings, because
        # the comparison matters: the unweighted mean is dominated by nodes with small ||T||, where
        # a relative error is large but contributes nothing to L; the ||T||^2-weighted version is
        # the one that measures the quantity L is actually made of. Reporting only the first would
        # produce a spectacular and meaningless "amplification" of the gradient error.
        wgt = (w * (T_ex * T_ex).sum(dim=(-2, -1)))
        node_err = {}
        for _o in (0, 1):
            _fa, ta_o, _a, _b = tree_field(tree, moments, pos, mass, qsel, args.theta, bool(_o),
                                           opening_mode=args.opening_mode)
            per_node_o = ((ta_o - T_ex).flatten(1).norm(dim=-1) /
                          T_ex.flatten(1).norm(dim=-1).clamp_min(1e-30))
            node_err[_o] = (
                float(per_node_o.mean().item()),
                float((wgt * per_node_o).sum().item() / wgt.sum().clamp_min(1e-30).item()),
            )
        print(f"    (per-node tidal error  p=0: unweighted {node_err[0][0]:.4e}, "
              f"||T||^2-weighted {node_err[0][1]:.4e}")
        print(f"                           p=1: unweighted {node_err[1][0]:.4e}, "
              f"||T||^2-weighted {node_err[1][1]:.4e}  -- L is built from the weighted column)")

        for order in (0, 1):
            def op_fn(p, _o=order):
                fa, ta, _nf, _nn = tree_field(tree, moments, p, mass, qsel, args.theta, bool(_o),
                                              opening_mode=args.opening_mode)
                return fa, ta
            L_op, g_op, T_op = vjp(op_fn, pos, qsel, w)
            # Same-order tensor error, so `amp` is a like-for-like ratio.
            node_err_u, node_err_w = node_err[order]
            gnum = float((g_op - g_ex).norm().item())
            gden = float(g_ex.norm().item())
            rel_g = gnum / max(gden, 1e-30)
            cos = float(torch.nn.functional.cosine_similarity(
                g_op.flatten(), g_ex.flatten(), dim=0).item())
            amp = rel_g / max(node_err_w, 1e-30)
            rows.append({"weighting": wname, "p": order, "L_exact": L_ex,
                         "rel_err_L": abs(L_op - L_ex) / max(abs(L_ex), 1e-30),
                         "grad_rel_err": rel_g, "grad_cosine": cos,
                         "node_tidal_rel_err_unweighted": node_err_u,
                         "node_tidal_rel_err_weighted": node_err_w,
                         "amplification_vs_weighted": amp,
                         "grad_norm_exact": gden, "grad_norm_operator": float(g_op.norm().item())})
            print(f"{wname:>10} {order:>2} | {L_ex:>12.6g} {rows[-1]['rel_err_L']:>10.3e} | "
                  f"{rel_g:>13.4e} {cos:>12.6f} | {node_err_w:>15.4e} {amp:>11.3f}")

    out = {"n": n, "n_query": int(qsel.numel()), "theta": args.theta, "seed": args.seed,
           "opening_mode": args.opening_mode, "max_leaf": args.max_leaf,
           "size_pad": args.size_pad,
           "loss": "density-weighted tidal energy  L = sum_i w_i ||T_i||_F^2",
           "rows": rows}
    amp = [r["amplification_vs_weighted"] for r in rows if r["weighting"] == "density"]
    print(f"\namplification, gradient error over the ||T||^2-WEIGHTED per-node tidal error "
          f"(density-weighted L): {min(amp):.3f} to {max(amp):.3f}")
    print("  <1: the VJP contracts the per-node errors into partial cancellation, so the gradient is")
    print("      more accurate than the tensor it came from;")
    print("  >1: they add coherently and a gradient-based reconstruction sees a worse error.")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
