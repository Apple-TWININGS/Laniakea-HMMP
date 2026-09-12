#!/usr/bin/env python
"""Diagnostic: is the anomalous theta-scaling of the second-derivative error real,
or an artefact of normalising by the total (near+far) field?

> **RETRACTED — DO NOT CITE THIS SCRIPT'S OUTPUT** (HANDOFF §2 R2). Its `far_cell` list
> contains cells at every level, but it expands them with `expand_leaf_particles`, which is
> only valid for leaf cells, so entire subtrees are silently dropped and the "exact
> reference" is not a sum over the same source set. The tidal expression it used to carry
> (`3 d d^T / r^2 - I / r^3`) was also missing a factor 1/r^3 — fixed here, but the
> expansion bug is not, and `scripts/sweep_multipole_order_tidal.py` supersedes it entirely.
> Retained only as a record of the retraction.

The concern
-----------
Dehnen's remainder bounds are ABSOLUTE errors of a single cell-cell interaction's
truncated expansion. Our headline measurement is a RELATIVE error of the complete
operator (exact near-leaf sums + truncated far field) against the true total field.
Those are different objects. In particular the denominator |T_total| is itself
theta-dependent: as theta grows, a different set of particles falls into the
"near, summed exactly" category. So the observed scaling of the ratio

    ||T_approx - T_exact|| / ||T_exact||

conflates (a) the genuine truncation error of the far field, (b) how much of the
field the far cells carry, and (c) the denominator.

What this script isolates
-------------------------
For each query node we take the *admitted far cells* and compare

    far multipole   vs   exact direct sum over the SAME source particles

i.e. the source set is held fixed and only the multipole truncation differs. That is
an absolute truncation error, directly comparable with Dehnen's bound. We report it
both absolutely and relative to the far-field's own norm, alongside the same
decomposition for the force, and the norms of the near and far contributions.
"""

from __future__ import annotations

import argparse
import json
import math

import numpy as np
import torch

from laniakea_hmmp.models.barnes_hut import BarnesHutTree


def far_exact_sums(tree, pos, mass, query, far_src, far_cell, eps=1e-4):
    """Exact direct sum over the member particles of the admitted far cells."""
    dev = pos.device
    n = pos.shape[0]
    force = torch.zeros(n, 3, device=dev)
    tidal = torch.zeros(n, 3, 3, device=dev)
    eye = torch.eye(3, device=dev)
    # Expand each (query, far cell) pair to (query, member particle) pairs.
    step = 200_000
    for b in range(0, far_src.numel(), step):
        s = far_src[b:b + step]
        c = far_cell[b:b + step]
        owner, pid, mask = tree.expand_leaf_particles(
            c.detach().cpu().numpy(), self_particles=s.detach().cpu().numpy()
        )
        if not mask.any():
            continue
        owner, pid = owner[mask], pid[mask]
        qi = torch.from_numpy(s.detach().cpu().numpy()[owner]).to(dev)
        pj = torch.from_numpy(pid).to(dev)
        d = pos[pj] - pos[qi]
        r2 = (d * d).sum(-1) + eps ** 2
        inv_r3 = r2.rsqrt() ** 3
        mw = mass[pj]
        force.index_add_(0, qi, mw.unsqueeze(-1) * d * inv_r3.unsqueeze(-1))
        contrib = 3.0 * (d.unsqueeze(-1) * d.unsqueeze(-2)) * (inv_r3 / r2).unsqueeze(-1).unsqueeze(-1)
        contrib = contrib - eye * inv_r3.unsqueeze(-1).unsqueeze(-1)
        tidal.index_add_(0, qi, mw.unsqueeze(-1).unsqueeze(-1) * contrib)
    return force[query], tidal[query]


def far_multipole(tree, moments, pos, query, far_src, far_cell, batch=4_000_000):
    """The truncated multipole far field (monopole) at the query nodes."""
    dev = pos.device
    com = moments["com"].to(dev)
    tot = moments["total_mass"].to(dev)
    n = pos.shape[0]
    force = torch.zeros(n, 3, device=dev)
    tidal = torch.zeros(n, 3, 3, device=dev)
    eye = torch.eye(3, device=dev)
    for b in range(0, far_src.numel(), batch):
        s, c = far_src[b:b + batch], far_cell[b:b + batch]
        if s.numel() == 0:
            break
        d = com[c] - pos[s]
        r2 = (d * d).sum(-1) + 1e-8
        inv_r3 = r2.rsqrt() ** 3
        mw = tot[c]
        force.index_add_(0, s, mw.unsqueeze(-1) * d * inv_r3.unsqueeze(-1))
        contrib = 3.0 * (d.unsqueeze(-1) * d.unsqueeze(-2)) * (inv_r3 / r2).unsqueeze(-1).unsqueeze(-1)
        contrib = contrib - eye * inv_r3.unsqueeze(-1).unsqueeze(-1)
        tidal.index_add_(0, s, mw.unsqueeze(-1).unsqueeze(-1) * contrib)
    return force[query], tidal[query]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--n-query", type=int, default=512)
    ap.add_argument("--thetas", default="0.2,0.3,0.4,0.5")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = np.load(args.npz, allow_pickle=True)
    rng = np.random.default_rng(args.seed)
    n_tot = data["pos"].shape[0]
    n = min(args.n, n_tot)
    sel = np.sort(rng.choice(n_tot, size=n, replace=False))
    pos = torch.from_numpy(data["pos"][sel].astype(np.float32)).to(dev)
    mass = torch.from_numpy(data["mass"][sel].astype(np.float32)).to(dev)
    tree = BarnesHutTree(pos.detach().cpu(), center=pos.mean(0).detach().cpu(),
                         size=float((pos.max(0).values - pos.min(0).values).max().item()),
                         max_leaf=16, max_depth=20)
    moments = tree.moments(mass.detach().cpu())
    q = torch.from_numpy(np.sort(rng.choice(n, size=min(args.n_query, n), replace=False))).to(dev)

    rows = []
    print("%6s %12s %12s %12s %12s %12s" % ("theta", "af/at", "Tf/Tt", "dA_far", "dT_far", "dT_far/|Tf|"))
    for th in [float(t) for t in args.thetas.split(",")]:
        fs, fc, ns, nc = tree.build_interaction_list(theta=th, device=dev, query_nodes=q)
        fm, tm = far_multipole(tree, moments, pos, q, fs, fc)
        fe, te = far_exact_sums(tree, pos, mass, q, fs, fc)
        # norms of the far contribution and of the full exact field
        af, tf = fe.norm().item(), te.norm().item()
        dA = (fm - fe).norm().item()
        dT = (tm - te).norm().item()
        rows.append({"theta": th, "far_force_norm": af, "far_tidal_norm": tf,
                     "abs_force_err": dA, "abs_tidal_err": dT,
                     "rel_force_err_far": dA / max(af, 1e-30),
                     "rel_tidal_err_far": dT / max(tf, 1e-30),
                     "n_far": int(fs.numel())})
        print("%6.2f %12.4f %12.4f %12.3e %12.3e %12.6f" % (
            th, dA, dT, dA, dT, dT / max(tf, 1e-30)))

    # scaling exponents over the valid regime (theta <= 0.577 per Salmon & Warren)
    def exponent(key):
        pts = [(r["theta"], r[key]) for r in rows if r["theta"] <= 0.577 and r[key] > 0]
        if len(pts) < 2:
            return None
        (t0, v0), (t1, v1) = pts[0], pts[-1]
        return math.log(v1 / v0) / math.log(t1 / t0)

    out = {"n": n, "n_query": int(q.numel()), "seed": args.seed, "rows": rows,
           "exponent_rel_force_err_far": exponent("rel_force_err_far"),
           "exponent_rel_tidal_err_far": exponent("rel_tidal_err_far"),
           "exponent_abs_force_err": exponent("abs_force_err"),
           "exponent_abs_tidal_err": exponent("abs_tidal_err")}
    print(json.dumps({k: v for k, v in out.items() if k != "rows"}, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
