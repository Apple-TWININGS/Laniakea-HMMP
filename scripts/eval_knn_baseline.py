#!/usr/bin/env python
"""Baseline: the same task done with a k-nearest-neighbour cutoff, at matched interaction count.

The question a referee asks first
---------------------------------
"Why do we need a tree at all? Take the k nearest neighbours and sum them directly." That is also
what most learned surrogates for N-body actually do (a kNN graph plus a message-passing layer), so
it is the baseline the paper has to answer rather than a straw man.

How the comparison is made fair
-------------------------------
On **interactions per query node**, not on wall-clock: the operator's cost is the length of its
interaction list plus the member particles of its near leaves, and the kNN baseline's cost is k. So
k is set to the operator's measured terms-per-node at the same opening angle (theta=0.5), and both
are reported with that number. Wall-clock on one device depends on implementation quality and would
let either side win or lose for the wrong reason; the interaction count does not.

Three quantities are compared, and the third is the one the conservation section cares about:
  * force error and tidal (Jacobian) error against the exact sum, at the query nodes;
  * momentum non-conservation, sum_i m_i a_i, over ALL nodes of a smaller cloud -- the kNN sum is
    pairwise antisymmetric and therefore should conserve momentum *exactly*, which is the
    structural property the tree operator gives up.

    python scripts/eval_knn_baseline.py --npz data_cache/camels_2M3.npz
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
from laniakea_hmmp.models.hmmp import HMMPLayer  # noqa: E402


def knn_force_tidal(pos, mass, query, k, eps, chunk=64):
    """Sum over the k nearest neighbours of each query node. Pairwise => treats each pair once."""
    q = query.numel()
    force = torch.zeros(q, 3, dtype=pos.dtype)
    tidal = torch.zeros(q, 3, 3, dtype=pos.dtype)
    eye = torch.eye(3, dtype=pos.dtype)
    for s in range(0, q, chunk):
        e = min(s + chunk, q)
        qi = query[s:e]
        d = pos.unsqueeze(0) - pos[qi].unsqueeze(1)          # (c,N,3)
        r2 = (d * d).sum(-1) + eps ** 2
        rows = torch.arange(e - s)
        r2[rows, qi] = float("inf")
        # k smallest, with a distance-biased tie-break so the selection is deterministic
        dist = r2 + 1e-12 * torch.arange(pos.shape[0], dtype=pos.dtype).unsqueeze(0)
        idx = dist.topk(k, dim=1, largest=False).indices          # (c,k)
        dd = d.gather(1, idx.unsqueeze(-1).expand(-1, -1, 3))     # (c,k,3) = x_j - x_i
        rr = r2.gather(1, idx)                                    # (c,k)
        inv_r3 = rr.rsqrt() ** 3
        mw = mass[idx]
        force[s:e] = (mw.unsqueeze(-1) * dd * inv_r3.unsqueeze(-1)).sum(1)
        outer = dd.unsqueeze(-1) * dd.unsqueeze(-2)
        contrib = 3.0 * outer * (inv_r3 / rr).unsqueeze(-1).unsqueeze(-1)
        contrib = contrib - eye * inv_r3.unsqueeze(-1).unsqueeze(-1)
        tidal[s:e] = (mw.unsqueeze(-1).unsqueeze(-1) * contrib).sum(1)
    return force, tidal


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--n-query", type=int, default=2048)
    ap.add_argument("--n-momentum", type=int, default=20000,
                    help="cloud size for the all-node momentum test")
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--k", type=int, default=None, help="override; default matches the operator")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-leaf", type=int, default=8)
    ap.add_argument("--max-depth", type=int, default=20)
    ap.add_argument("--size-pad", type=float, default=1.05)
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--out", default="outputs/knn_baseline.json")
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
    size = float((pos.max(0).values - pos.min(0).values).max().item()) * args.size_pad
    tree = BarnesHutTree(pos, center=center, size=size, max_leaf=args.max_leaf,
                         max_depth=args.max_depth)
    moments = tree.moments(mass)
    qsel = torch.from_numpy(np.sort(rng.choice(n, size=min(args.n_query, n), replace=False)))

    # --- matched interaction count, measured on the operator -------------------------------
    fs, fc, ns, nc = tree.build_interaction_list(theta=args.theta, device=torch.device("cpu"),
                                                 query_nodes=qsel)
    _owner, _pid, mask = tree.expand_leaf_particles(nc.numpy(), self_particles=ns.numpy())
    near_pairs = int(mask.sum())
    terms = (int(fs.numel()) + near_pairs) / max(qsel.numel(), 1)
    k = args.k if args.k is not None else max(1, int(round(terms)))
    print(f"[camels] n={n} Q={qsel.numel()} theta={args.theta}")
    print(f"  operator interaction list: {int(fs.numel())} far + {near_pairs} near-pair terms "
          f"= {terms:.1f} terms per query node  ->  k = {k} for the kNN baseline")

    chunk = max(1, min(256, int(4.0e7 // max(n, 1))))
    fe, te = exact_field(pos, mass, qsel, args.softening, chunk)
    den_f = fe.norm(dim=-1).clamp_min(1e-30)
    den_t = te.flatten(1).norm(dim=-1).clamp_min(1e-30)

    res = {}
    for tag in ("tree_p0", "tree_p1"):
        order = 1 if tag.endswith("p1") else 0
        fa, ta, _a, _b = tree_field(tree, moments, pos, mass, qsel, args.theta, bool(order))
        res[tag] = {
            "force_rel_err_mean": float(((fa - fe).norm(dim=-1) / den_f).mean().item()),
            "tidal_rel_err_mean": float((((ta - te).flatten(1).norm(dim=-1)) / den_t).mean().item()),
            "terms_per_node": terms,
        }
    fa, ta = knn_force_tidal(pos, mass, qsel, k, args.softening)
    res["knn"] = {
        "k": k,
        "force_rel_err_mean": float(((fa - fe).norm(dim=-1) / den_f).mean().item()),
        "tidal_rel_err_mean": float(((ta - te).flatten(1).norm(dim=-1) / den_t).mean().item()),
        "terms_per_node": float(k),
    }

    print(f"\n  {'engine':>9} {'terms/node':>11} {'force err':>12} {'tidal err':>12} {'T/F':>6}")
    for tag, r in res.items():
        print(f"  {tag:>9} {r['terms_per_node']:>11.1f} {r['force_rel_err_mean']:>12.6f} "
              f"{r['tidal_rel_err_mean']:>12.6f} "
              f"{r['tidal_rel_err_mean']/max(r['force_rel_err_mean'],1e-30):>6.2f}")

    # --- momentum over ALL nodes of a smaller cloud ----------------------------------------
    nm = min(args.n_momentum, n)
    selm = np.sort(rng.choice(n_tot, size=min(nm, n_tot), replace=False))
    pm = torch.from_numpy(data["pos"][selm].astype(np.float32))
    mm = torch.from_numpy(data["mass"][selm].astype(np.float32))
    treem = BarnesHutTree(pm, center=pm.mean(0).detach(),
                          size=float((pm.max(0).values - pm.min(0).values).max().item()) * args.size_pad,
                          max_leaf=args.max_leaf, max_depth=args.max_depth)
    mom = treem.moments(mm)          # NOT tree.moments: different particle set (the typo that
                                     # made the first run of this fail with a shape mismatch)
    allidx = torch.arange(nm)
    fe_m, _te_m = exact_field(pm, mm, allidx, args.softening, max(1, int(4.0e7 // max(nm, 1))))
    fk, _tk = knn_force_tidal(pm, mm, allidx, k, args.softening)
    fa0, _ta0, _x, _y = tree_field(treem, mom, pm, mm, allidx, args.theta, False)
    fa1, _ta1, _x2, _y2 = tree_field(treem, mom, pm, mm, allidx, args.theta, True)

    def momrel(a):
        return float((mm.unsqueeze(-1) * a).sum(0).norm() / (mm * a.norm(dim=-1)).sum())

    res["momentum"] = {"n": int(nm), "exact": momrel(fe_m), "knn": momrel(fk),
                       "tree_p0": momrel(fa0), "tree_p1": momrel(fa1)}
    print(f"\n  momentum  ||sum m a|| / sum m||a||  over all {nm} nodes (0 = conserved):")
    for tag in ("exact", "knn", "tree_p0", "tree_p1"):
        print(f"    {tag:>8}: {res['momentum'][tag]:.4e}")

    out = {"n": n, "n_query": int(qsel.numel()), "theta": args.theta, "k": k,
           "operator_terms_per_node": terms, "results": res}
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
