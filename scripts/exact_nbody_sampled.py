#!/usr/bin/env python
"""Exact N-body validation of the HMMP operator at full scale, by sampling query nodes.

Why this exists
---------------
Validating a hierarchical force operator against brute-force truth normally costs O(N^2),
which caps the check at a few thousand particles (our earlier comparison used N=2000, and
concurrent differentiable-FMM work reports up to N ~ 1e5). But the brute-force reference only
has to be evaluated *at the nodes we report an error for*. Restricting the octree descent to a
sampled query set makes the reference O(Q*N) instead of O(N^2), so the comparison becomes
affordable at 2.3M.

What is compared
----------------
Two quantities, both for the *complete* operator (exact near-leaf direct sums + truncated
multipole far field), never the far field alone:

  * acceleration   a_i   = sum_j m_j d / r^3
  * tidal tensor   T_i   = da_i/dx_i = sum_j m_j [ -I/r^3 + 3 d d^T / r^5 ]

with d = x_j - x_i and r^2 = |d|^2 + eps^2. The tidal tensor is the object a gradient-based
reconstruction actually differentiates (d(force)/d(position)), so measuring it is the point:
the classical literature bounds the force remainder and only *flags* the second derivative
qualitatively (Dehnen 2014, sec. 7.4).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from laniakea_hmmp.models.barnes_hut import BarnesHutTree


def _rel_err_stats(approx: torch.Tensor, exact: torch.Tensor) -> dict:
    """Global norm-ratio error plus the per-node relative-error distribution."""
    num = (approx - exact).norm(dim=-1) if approx.dim() == 2 else (approx - exact).flatten(1).norm(dim=-1)
    den = exact.norm(dim=-1) if exact.dim() == 2 else exact.flatten(1).norm(dim=-1)
    per = (num / den.clamp_min(1e-30)).detach().cpu()
    return {
        "global_rel_err": float(num.norm().item() / den.norm().clamp_min(1e-30).item()),
        "mean_rel_err": float(per.mean().item()),
        "median_rel_err": float(per.median().item()),
        "p90_rel_err": float(torch.quantile(per, 0.90).item()),
        "p99_rel_err": float(torch.quantile(per, 0.99).item()),
        "max_rel_err": float(per.max().item()),
        "cosine": float(
            torch.nn.functional.cosine_similarity(
                approx.flatten(), exact.flatten(), dim=0
            ).item()
        ),
    }


def tree_field(tree, moments, pos, mass, query, theta, use_quadrupole, batch=4_000_000):
    """Complete HMMP operator (far multipole + exact near leaves) at `query` nodes."""
    dev = pos.device
    fs, fc, ns, nc = tree.build_interaction_list(
        theta=theta, device=dev, query_nodes=query
    )
    com = moments["com"].to(dev)
    tot = moments["total_mass"].to(dev)
    quad = moments["quadrupole"].to(dev) if use_quadrupole else None

    n = pos.shape[0]
    force = torch.zeros(n, 3, device=dev)
    tidal = torch.zeros(n, 3, 3, device=dev)
    eye = torch.eye(3, device=dev)

    # ---- far field: one multipole per admitted cell -------------------------------
    for b in range(0, fs.numel(), batch):
        s, c = fs[b:b + batch], fc[b:b + batch]
        if s.numel() == 0:
            break
        d = com[c] - pos[s]                                  # toward the cell COM
        r2 = (d * d).sum(-1) + 1e-8
        inv_r3 = r2.rsqrt() ** 3
        mw = tot[c]
        force.index_add_(0, s, mw.unsqueeze(-1) * d * inv_r3.unsqueeze(-1))
        contrib = 3.0 * (d.unsqueeze(-1) * d.unsqueeze(-2)) / r2.unsqueeze(-1).unsqueeze(-1)
        contrib = contrib - eye * inv_r3.unsqueeze(-1).unsqueeze(-1)
        tidal.index_add_(0, s, mw.unsqueeze(-1).unsqueeze(-1) * contrib)
        if use_quadrupole:
            dist = r2.sqrt()
            rhat = d / dist.unsqueeze(-1)
            inv_r4 = inv_r3 / dist
            qc = quad[c]
            tr_d = qc.diagonal(dim1=-2, dim2=-1).sum(-1)
            d_rhat = torch.einsum("bIJ,bJ->bI", qc, rhat)
            r_d_r = torch.einsum("bI,bI->b", d_rhat, rhat)
            a_quad = -6.0 * d_rhat - 3.0 * tr_d.unsqueeze(-1) * rhat + 15.0 * r_d_r.unsqueeze(-1) * rhat
            force.index_add_(0, s, 0.5 * a_quad * inv_r4.unsqueeze(-1))

    # ---- near field: exact direct sums over non-admitted leaves -------------------
    for b in range(0, ns.numel(), batch):
        s, c = ns[b:b + batch], nc[b:b + batch]
        if s.numel() == 0:
            break
        owner, pid, mask = tree.expand_leaf_particles(
            c.detach().cpu().numpy(), self_particles=s.detach().cpu().numpy()
        )
        if not mask.any():
            continue
        owner, pid = owner[mask], pid[mask]
        qi = torch.from_numpy(s.detach().cpu().numpy()[owner]).to(dev)
        pj = torch.from_numpy(pid).to(dev)
        d = pos[pj] - pos[qi]
        r2 = (d * d).sum(-1) + 1e-8
        inv_r3 = r2.rsqrt() ** 3
        mw = mass[pj]
        force.index_add_(0, qi, mw.unsqueeze(-1) * d * inv_r3.unsqueeze(-1))
        contrib = 3.0 * (d.unsqueeze(-1) * d.unsqueeze(-2)) / r2.unsqueeze(-1).unsqueeze(-1)
        contrib = contrib - eye * inv_r3.unsqueeze(-1).unsqueeze(-1)
        tidal.index_add_(0, qi, mw.unsqueeze(-1).unsqueeze(-1) * contrib)

    return force[query], tidal[query], fs.numel(), ns.numel()


def exact_field(pos, mass, query, eps, chunk):
    """Brute-force O(Q*N) reference at `query`, chunked over queries."""
    n = pos.shape[0]
    q = query.numel()
    force = torch.zeros(q, 3, device=pos.device)
    tidal = torch.zeros(q, 3, 3, device=pos.device)
    eye = torch.eye(3, device=pos.device)
    for s in range(0, q, chunk):
        e = min(s + chunk, q)
        qi = query[s:e]
        d = pos.unsqueeze(0) - pos[qi].unsqueeze(1)          # (c,N,3) = x_j - x_i
        r2 = (d * d).sum(-1) + eps ** 2
        rows = torch.arange(e - s, device=pos.device)
        r2[rows, qi] = float("inf")                          # exclude self; see tidal term
        inv_r3 = r2.rsqrt() ** 3
        m = mass.unsqueeze(0).unsqueeze(-1)
        force[s:e] = (m * inv_r3.unsqueeze(-1) * d).sum(1)
        contrib = 3.0 * (d.unsqueeze(-1) * d.unsqueeze(-2)) / r2.unsqueeze(-1).unsqueeze(-1)
        contrib = contrib - eye * inv_r3.unsqueeze(-1).unsqueeze(-1)
        tidal[s:e] = (m.unsqueeze(-1) * contrib).sum(1)
    return force, tidal


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--n", type=int, required=True, help="total particles in the tree")
    ap.add_argument("--n-query", type=int, default=1024)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--quadrupole", action="store_true")
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-leaf", type=int, default=16)
    ap.add_argument("--max-depth", type=int, default=20)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    data = np.load(args.npz, allow_pickle=True)
    n_tot = data["pos"].shape[0]
    n = min(args.n, n_tot)
    rng = np.random.default_rng(args.seed)
    sel = np.sort(rng.choice(n_tot, size=n, replace=False)) if n_tot > n else np.arange(n_tot)
    pos_np = data["pos"][sel].astype(np.float32)
    mass_np = data["mass"][sel].astype(np.float32)

    pos = torch.from_numpy(pos_np).to(dev)
    mass = torch.from_numpy(mass_np).to(dev)
    center = pos.mean(0).detach().cpu()
    size = float((pos.max(0).values - pos.min(0).values).max().item())

    # query sample: distinct nodes, drawn independently of the tree build
    qsel = torch.from_numpy(
        np.sort(rng.choice(n, size=min(args.n_query, n), replace=False))
    ).to(dev)

    t0 = time.time()
    tree = BarnesHutTree(pos.detach().cpu(), center=center, size=size,
                         max_leaf=args.max_leaf, max_depth=args.max_depth)
    moments = tree.moments(mass.detach().cpu())
    t_tree = time.time() - t0

    t0 = time.time()
    fa, ta, n_far, n_near = tree_field(tree, moments, pos, mass, qsel, args.theta,
                                       args.quadrupole)
    t_opf = time.time() - t0

    chunk = max(1, min(256, int(4.0e7 // max(n, 1))))
    t0 = time.time()
    fe, te = exact_field(pos, mass, qsel, args.softening, chunk)
    t_exact = time.time() - t0

    res = {
        "n": n, "n_query": int(qsel.numel()), "theta": args.theta,
        "quadrupole": bool(args.quadrupole), "softening": args.softening,
        "seed": args.seed, "device": str(dev),
        "interaction_far_entries": int(n_far), "interaction_near_entries": int(n_near),
        "time_tree_build_s": t_tree, "time_operator_s": t_opf,
        "time_exact_reference_s": t_exact, "exact_chunk": chunk,
        "mass_std": float(mass.std().item()),
        "force": _rel_err_stats(fa, fe),
        "tidal": _rel_err_stats(ta, te),
    }
    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
