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

**Fixed 2026-09-12 (see `docs/PROVENANCE.md` §3.4).** This script used to build the tidal
tensor as ``3 d d^T / r^2 - I / r^3``, which is missing a factor ``1/r^3`` on the first term and
is therefore *not* the Jacobian of the force (it is right only at r = 1). It also applied the
quadrupole to the force only, so the "tidal" column was monopole-far-field at best. Both are
fixed; the tidal sums now come from the single canonical reference
``laniakea_hmmp.models.exact_field``, which `tests/test_tidal_tensor.py` pins against autograd.
Any JSON produced by this script before that date has an invalid ``tidal`` block.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from laniakea_hmmp.models.barnes_hut import BarnesHutTree
from laniakea_hmmp.models.exact_field import exact_force_and_tidal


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


def tree_field(tree, moments, pos, mass, query, theta, use_quadrupole, batch=4_000_000,
               opening_mode="center", softening=1e-4):
    """Complete HMMP operator (far multipole + exact near leaves) at `query` nodes.

    ``opening_mode`` selects the Barnes-Hut acceptance test; all three live in
    ``BarnesHutTree.build_interaction_list``:

      * ``"com"``      -- distance to the cell's centre of **mass**, which is also the point
                          the multipole is expanded about. This is the published criterion
                          (Barnes & Hut 1986 as restated by Becciani et al. 2000; GADGET-1;
                          SWIFT ``multipole_accept.h``) and what production codes use.
      * ``"center"``   -- distance to the cell's **geometric** centre. **Not** the published
                          criterion, and strictly more permissive: it bounds a different
                          point from the expansion centre. This is the default here only to
                          preserve the behaviour that produced the already-committed
                          artifacts; new measurements should state which they used.
      * ``"surface"``  -- distance to the cell's circumsphere boundary.

    The cell moments are forwarded to the descent because ``"com"`` needs them.
    """
    dev = pos.device
    fs, fc, ns, nc = tree.build_interaction_list(
        theta=theta, device=dev, query_nodes=query, opening_mode=opening_mode,
        com=moments["com"],
    )
    com = moments["com"].to(dev)
    tot = moments["total_mass"].to(dev)
    quad = moments["quadrupole"].to(dev) if use_quadrupole else None

    n = pos.shape[0]
    # Accumulators follow the INPUT dtype rather than the global default. Pinning the source arrays
    # to float32 while letting these inherit torch.set_default_dtype() raised
    # "index_add_(): self (Double) and source (Float) must have the same scalar type" for any caller
    # working in float64 -- the same defect class as BarnesHutTree.moments(). Float32 callers, which
    # are all the shipped ones, are bit-identical.
    _dt = pos.dtype
    force = torch.zeros(n, 3, device=dev, dtype=_dt)
    tidal = torch.zeros(n, 3, 3, device=dev, dtype=_dt)
    eye = torch.eye(3, device=dev, dtype=_dt)

    # ---- far field: one multipole per admitted cell -------------------------------
    for b in range(0, fs.numel(), batch):
        s, c = fs[b:b + batch], fc[b:b + batch]
        if s.numel() == 0:
            break
        d = com[c] - pos[s]                                  # toward the cell COM
        r2 = (d * d).sum(-1) + 1e-8
        inv_r3 = r2.rsqrt() ** 3
        inv_r5 = inv_r3 / r2                                 # 1/r^5 (PROVENANCE 3.4)
        mw = tot[c]
        force.index_add_(0, s, mw.unsqueeze(-1) * d * inv_r3.unsqueeze(-1))
        contrib = 3.0 * (d.unsqueeze(-1) * d.unsqueeze(-2)) * inv_r5.unsqueeze(-1).unsqueeze(-1)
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
            # Quadrupole contributes to the tidal tensor too (it did not before): the
            # derivative of a_quad, see HMMPLayer.far_field_acceleration_and_tidal.
            rhat_rhat = rhat.unsqueeze(-1) * rhat.unsqueeze(-2)
            cross = (d_rhat.unsqueeze(-1) * rhat.unsqueeze(-2)
                     + rhat.unsqueeze(-1) * d_rhat.unsqueeze(-2))
            t_quad = 0.5 * inv_r5.unsqueeze(-1).unsqueeze(-1) * (
                6.0 * qc
                + (3.0 * tr_d - 15.0 * r_d_r).unsqueeze(-1).unsqueeze(-1) * eye
                - 30.0 * cross
                - (15.0 * tr_d - 105.0 * r_d_r).unsqueeze(-1).unsqueeze(-1) * rhat_rhat
            )
            tidal.index_add_(0, s, t_quad)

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
        # The softening used to be hardcoded as ``+ 1e-8`` here, silently ignoring the
        # ``--softening`` argument; that made ``--softening 0`` (or anything but 1e-4) compare two
        # different operators against the reference. It now follows the argument.
        r2 = (d * d).sum(-1) + float(softening) ** 2
        inv_r3 = r2.rsqrt() ** 3
        inv_r5 = inv_r3 / r2
        mw = mass[pj]
        force.index_add_(0, qi, mw.unsqueeze(-1) * d * inv_r3.unsqueeze(-1))
        contrib = 3.0 * (d.unsqueeze(-1) * d.unsqueeze(-2)) * inv_r5.unsqueeze(-1).unsqueeze(-1)
        contrib = contrib - eye * inv_r3.unsqueeze(-1).unsqueeze(-1)
        tidal.index_add_(0, qi, mw.unsqueeze(-1).unsqueeze(-1) * contrib)

    return force[query], tidal[query], fs.numel(), ns.numel()


def exact_field(pos, mass, query, eps, chunk):
    """Brute-force O(Q*N) reference at `query`, chunked over queries.

    Delegates to the single canonical implementation so this formula exists in exactly one
    place; `tests/test_tidal_tensor.py` pins it to the autograd Jacobian of the force.
    """
    return exact_force_and_tidal(pos, mass, query=query, softening=eps, chunk=chunk)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--n", type=int, required=True, help="total particles in the tree")
    ap.add_argument("--n-query", type=int, default=1024)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--quadrupole", action="store_true")
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--query-seed", type=int, default=None,
                    help="draw the QUERY sample with this seed while keeping the particle "
                         "subsample (and therefore the tree) identical; used to put error bars "
                         "on a reported error without confounding it with a different tree")
    ap.add_argument("--opening-mode", default="com", choices=["center", "surface", "com"],
                    help="acceptance test; 'com' (distance to the cell centre of mass) is the "
                         "published criterion and the default here. 'center' measures to the "
                         "geometric cell centre instead -- see docs/PROVENANCE.md, section 3.5.")
    ap.add_argument("--legacy-geometry", action="store_true",
                    help="reproduce the pre-D8 tree construction")
    ap.add_argument("--legacy-mean-root", action="store_true",
                    help="with --legacy-geometry, also centre the root on the positional mean "
                         "(defect D8b)")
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

    # query sample: distinct nodes, drawn independently of the tree build. A separate
    # --query-seed re-draws only this sample, so two runs differ in the queries alone.
    qseed = args.seed if args.query_seed is None else args.query_seed
    qrng = np.random.default_rng(qseed)
    qsel = torch.from_numpy(
        np.sort(qrng.choice(n, size=min(args.n_query, n), replace=False))
    ).to(dev)

    t0 = time.time()
    # The tree derives a bounding-box root (defect D8b) and uses octant centres (D8a). ``size``
    # is kept as a lower bound; ``legacy_geometry`` reproduces the pre-fix construction.
    tree = BarnesHutTree(pos.detach().cpu(),
                         center=pos.mean(0).detach().cpu() if args.legacy_mean_root else None,
                         size=size, max_leaf=args.max_leaf, max_depth=args.max_depth,
                         legacy_geometry=args.legacy_geometry)
    moments = tree.moments(mass.detach().cpu())
    t_tree = time.time() - t0

    t0 = time.time()
    fa, ta, n_far, n_near = tree_field(tree, moments, pos, mass, qsel, args.theta,
                                       args.quadrupole, opening_mode=args.opening_mode,
                                       softening=args.softening)
    t_opf = time.time() - t0

    chunk = max(1, min(256, int(4.0e7 // max(n, 1))))
    t0 = time.time()
    fe, te = exact_field(pos, mass, qsel, args.softening, chunk)
    t_exact = time.time() - t0

    res = {
        "n": n, "n_query": int(qsel.numel()), "theta": args.theta,
        "quadrupole": bool(args.quadrupole), "softening": args.softening,
        "seed": args.seed, "query_seed": qseed, "opening_mode": args.opening_mode,
        "max_leaf": args.max_leaf, "max_depth": args.max_depth, "device": str(dev),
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
