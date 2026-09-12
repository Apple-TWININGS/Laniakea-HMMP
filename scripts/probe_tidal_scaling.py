#!/usr/bin/env python
"""Probe: does the *gradient* of a truncated multipole force converge more slowly
than the force itself?

> **SUPERSEDED / HAS A FIXED DEFECT.** The tidal tensor below used to be written as
> ``3 d d^T / r^2 - I / r^3``, which is missing a factor ``1/r^3`` on the first term and is
> therefore not the Jacobian of the force (see `docs/PROVENANCE.md` §3.4 and
> `scripts/diagnose_tidal_convention.py`). The expression is fixed here, but for anything
> that matters use `scripts/sweep_multipole_order_tidal.py` (order sweep) and
> `laniakea_hmmp.models.exact_field` (reference) instead of this scratch probe.

This is a scratch experiment, not part of the paper. It exists to test, before we
commit to a direction, whether there is a real quantitative effect behind the
observation that differentiable tree/FMM solvers need higher expansion order for
gradients than for forces.

Object being compared
---------------------
The exact acceleration and its Jacobian with respect to the *query* position
(the tidal tensor, i.e. what a gradient-based reconstruction differentiates):

    a_i   = sum_j m_j d / r^3                with d = x_j - x_i, r^2 = |d|^2 + eps^2
    T_i   = da_i/dx_i = sum_j m_j [ 3 d d^T / r^5 - I / r^3 ]

The tree operator approximates exactly the same two quantities: far cells are
collapsed to their multipole, near leaves are summed directly. Because both
expressions are the same functional form, any difference in how their error
scales with (R/r) is a property of the operator, not of the implementation.

If the gradient error scales with one extra power of 1/r (as differentiating the
remainder suggests), the tidal error must be worse by a factor of order 1/r -- and
that factor is what would make inference need a more conservative opening angle.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from laniakea_hmmp.data.graph import construct_cosmic_graph
from laniakea_hmmp.data.synthetic import generate_particle_cloud
from laniakea_hmmp.models.barnes_hut import BarnesHutTree


def exact_force_and_tidal(pos, mass, eps, chunk=512):
    """Exact pairwise acceleration and tidal tensor, chunked over query nodes.

    Convention (matches ``barnes_hut.exact_force``): ``d = x_j - x_i``, so particle
    ``i`` is pulled toward particle ``j``. The self term must be masked: it vanishes
    in the force (``d = 0``) but contributes ``-I/eps^3`` to the tidal tensor, which
    would otherwise dominate the norm.
    """
    n = pos.shape[0]
    force = torch.zeros(n, 3)
    tidal = torch.zeros(n, 3, 3)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d = pos.unsqueeze(0) - pos[s:e].unsqueeze(1)       # (c,N,3) = x_j - x_i
        r2 = (d * d).sum(-1) + eps**2                      # (c,N)
        # mask self-interaction
        rows = torch.arange(e - s)
        r2[rows, rows + s] = float("inf")
        inv_r3 = r2.rsqrt() ** 3
        m = mass.unsqueeze(0).unsqueeze(-1)                # (1,N,1)
        force[s:e] = (m * inv_r3.unsqueeze(-1) * d).sum(1)
        outer = d.unsqueeze(-1) * d.unsqueeze(-2)          # (c,N,3,3)
        contrib = 3.0 * outer * (inv_r3 / r2).unsqueeze(-1).unsqueeze(-1)  # 1/r^5, see PROVENANCE 3.4
        contrib -= torch.eye(3) * inv_r3.unsqueeze(-1).unsqueeze(-1)
        tidal[s:e] = (m.unsqueeze(-1) * contrib).sum(1)
    return force, tidal


def tree_force_and_tidal(tree, moments, pos, mass, theta, use_quadrupole, batch=2_000_000):
    """Tree approximation to the same two quantities (monopole far field + exact leaves)."""
    fs, fc, ns, nc = tree.build_interaction_list(theta=theta, device=torch.device("cpu"))
    com = moments["com"]
    total_mass = moments["total_mass"]
    n = pos.shape[0]
    force = torch.zeros(n, 3)
    tidal = torch.zeros(n, 3, 3)

    # far field
    for b in range(0, fs.numel(), batch):
        s = fs[b:b + batch]
        c = fc[b:b + batch]
        if s.numel() == 0:
            break
        d = com[c] - pos[s]                       # (B,3) toward the cell COM
        r2 = (d * d).sum(-1) + 1e-8
        inv_r3 = r2.rsqrt() ** 3
        mw = total_mass[c]
        force.index_add_(0, s, mw.unsqueeze(-1) * d * inv_r3.unsqueeze(-1))
        outer = d.unsqueeze(-1) * d.unsqueeze(-2)
        contrib = 3.0 * outer * (inv_r3 / r2).unsqueeze(-1).unsqueeze(-1)  # 1/r^5, see PROVENANCE 3.4
        contrib -= torch.eye(3) * inv_r3.unsqueeze(-1).unsqueeze(-1)
        tidal.index_add_(0, s, mw.unsqueeze(-1).unsqueeze(-1) * contrib)

    # near leaves (exact direct sums, therefore identical form to the exact sum)
    for b in range(0, ns.numel(), batch):
        s = ns[b:b + batch]
        c = nc[b:b + batch]
        if s.numel() == 0:
            break
        owner, pid, mask = tree.expand_leaf_particles(c.numpy(), self_particles=s.numpy())
        if not mask.any():
            continue
        owner, pid = owner[mask], pid[mask]
        qi = torch.from_numpy(s.numpy()[owner])
        pj = torch.from_numpy(pid)
        d = pos[pj] - pos[qi]
        r2 = (d * d).sum(-1) + 1e-8
        inv_r3 = r2.rsqrt() ** 3
        mw = mass[pj]
        force.index_add_(0, qi, mw.unsqueeze(-1) * d * inv_r3.unsqueeze(-1))
        outer = d.unsqueeze(-1) * d.unsqueeze(-2)
        contrib = 3.0 * outer * (inv_r3 / r2).unsqueeze(-1).unsqueeze(-1)  # 1/r^5, see PROVENANCE 3.4
        contrib -= torch.eye(3) * inv_r3.unsqueeze(-1).unsqueeze(-1)
        tidal.index_add_(0, qi, mw.unsqueeze(-1).unsqueeze(-1) * contrib)

    return force, tidal


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--thetas", default="0.3,0.5,0.6,0.7,0.8")
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    particles = generate_particle_cloud(n_particles=args.n, grid_n=32, seed=args.seed)
    g = construct_cosmic_graph(particles, k=12)
    pos = g["pos"].float()
    mass = g["mass"].float()
    center = pos.mean(0)
    size = float((pos.max(0).values - pos.min(0).values).max().item())

    ex_f, ex_t = exact_force_and_tidal(pos, mass, args.softening)
    f_num = ex_f.norm().item()
    t_num = ex_t.norm().item()
    print(f"N={args.n}  |a_exact|={f_num:.6f}  |T_exact|={t_num:.6f}")
    print(f"{'theta':>6} {'force_relerr':>14} {'tidal_relerr':>14} {'ratio T/a':>12} "
          f"{'mean|d|':>10}")

    rows = []
    tree = BarnesHutTree(pos, center=center, size=size, max_leaf=16, max_depth=20)
    moments = tree.moments(mass)
    for theta in [float(t) for t in args.thetas.split(",")]:
        ap_f, ap_t = tree_force_and_tidal(tree, moments, pos, mass, theta, False)
        fe = (ap_f - ex_f).norm().item() / f_num
        te = (ap_t - ex_t).norm().item() / t_num
        # typical interaction distance, to interpret the extra 1/r factor
        fs, fc, _, _ = tree.build_interaction_list(theta=theta, device=torch.device("cpu"))
        with torch.no_grad():
            dmean = (moments["com"][fc] - pos[fs]).norm(dim=-1).mean().item()
        rows.append({"theta": theta, "force_relerr": fe, "tidal_relerr": te,
                     "ratio": te / max(fe, 1e-30), "mean_interaction_dist": dmean})
        print(f"{theta:>6.2f} {fe:>14.6e} {te:>14.6e} {te/max(fe,1e-30):>12.3f} {dmean:>10.4f}")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump({"n": args.n, "softening": args.softening, "seed": args.seed,
                       "exact_force_norm": f_num, "exact_tidal_norm": t_num,
                       "rows": rows}, fh, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
