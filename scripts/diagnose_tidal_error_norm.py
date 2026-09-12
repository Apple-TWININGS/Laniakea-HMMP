#!/usr/bin/env python
"""Scratch: is the N-dependence of the ABSOLUTE tidal error ratio a float32 artefact?

The sweep reports two ratios between multipole orders:
  * ratio_rel  -- per-node mean of ||err||/||T_i||   (robust, averaged over all nodes)
  * ratio_abs  -- ||err||_F over the whole query set (norm-weighted: dominated by the
                  nodes with the largest |T|, i.e. the densest regions)
The force gives the same answer through both (r*theta ~ 1.10-1.19). The tidal gives
r*theta ~ 0.86 through ratio_rel but a strongly N-dependent value through ratio_abs
(2.1 at N=2000, 1.4 at N=32000, theta=0.15). This probe asks why.

Rival explanations:
  (a) physics -- the p0 and p1 remainder norms are dominated by different cells, and the
      depth of the densest clusters grows with N;
  (b) numerics -- the operator and the reference are summed in float32, so at nodes with a
      very large |T| (close neighbours) the difference of the two sums is round-off noise,
      which is identical for p=0 and p=1 and therefore drives the ratio towards 1.

Discriminator: per node, compare ||err|| against a float32 cancellation floor
``eps32 * sum_of_absolute_terms``, and look at the ratio err0/err1 within |T| deciles.
If the largest-|T| nodes sit at the floor with err0 ~ err1, (b) is the explanation.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from laniakea_hmmp.data.synthetic import generate_particle_cloud
from laniakea_hmmp.models.barnes_hut import BarnesHutTree
from laniakea_hmmp.models.exact_field import exact_force_and_tidal
from laniakea_hmmp.models.hmmp import HMMP

EPS32 = float(np.finfo(np.float32).eps)


def per_node_magnitudes(tree, moments, pos, mass, ll, batch=1 << 20):
    """Per-node sum of the *magnitudes* of every term the operator accumulates.

    This is the scale against which float32 cancellation is measured: the accumulated
    error of a sum is ~ eps * sum|terms|, regardless of how small the result is.
    """
    dev = pos.device
    far_src, far_cell, near_src, near_cell = ll
    com = moments["com"].to(dev)
    tot = moments["total_mass"].to(dev)
    eye = torch.eye(3, device=dev, dtype=pos.dtype)
    mag = torch.zeros(pos.shape[0], device=dev, dtype=pos.dtype)

    for b in range(0, far_src.numel(), batch):
        s, c = far_src[b:b + batch], far_cell[b:b + batch]
        if s.numel() == 0:
            break
        d = com[c] - pos[s]
        r2 = (d * d).sum(-1) + 1e-8
        inv_r3 = r2.rsqrt() ** 3
        rhat = d / r2.sqrt().unsqueeze(-1)
        rr = rhat.unsqueeze(-1) * rhat.unsqueeze(-2)
        t = (3.0 * rr - eye) * inv_r3.unsqueeze(-1).unsqueeze(-1)
        mag = mag.index_add_(0, s, tot[c] * t.flatten(1).norm(dim=-1))

    for b in range(0, near_src.numel(), batch):
        s, c = near_src[b:b + batch], near_cell[b:b + batch]
        if s.numel() == 0:
            break
        s_np = s.detach().cpu().numpy()
        owner, pid, mask = tree.expand_leaf_particles(c.detach().cpu().numpy(),
                                                      self_particles=s_np)
        if not mask.any():
            continue
        owner, pid = owner[mask], pid[mask]
        qi = torch.from_numpy(s_np[owner]).to(dev)
        pj = torch.from_numpy(pid).to(dev)
        d = pos[pj] - pos[qi]
        r2 = (d * d).sum(-1) + 1e-8
        inv_r3 = r2.rsqrt() ** 3
        rhat = d / r2.sqrt().unsqueeze(-1)
        rr = rhat.unsqueeze(-1) * rhat.unsqueeze(-2)
        t = (3.0 * rr - eye) * inv_r3.unsqueeze(-1).unsqueeze(-1)
        term = mass[pj] * t.flatten(1).norm(dim=-1)
        mag = mag.index_add_(0, qi, term)
    return mag


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=8000)
    ap.add_argument("--thetas", type=float, nargs="+", default=[0.15, 0.5])
    ap.add_argument("--grid-n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opening-mode", default="center", choices=["center", "surface"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    p = generate_particle_cloud(n_particles=args.n, grid_n=args.grid_n, seed=args.seed)
    pos = torch.from_numpy(p["pos"]).float()
    mass = torch.from_numpy(p["mass"]).float()
    center = pos.mean(0).detach()
    size = float((pos.max(0).values - pos.min(0).values).max().item()) * 1.05
    tree = BarnesHutTree(pos, center=center, size=size, max_leaf=8, max_depth=20)
    moments = tree.moments(mass)
    _f, exact_t = exact_force_and_tidal(pos, mass, softening=1e-4)
    mag_self = exact_t.flatten(1).norm(dim=-1)

    layers = {o: HMMP(node_dim=2, hidden_dim=8, n_layers=1, max_leaf=8, max_depth=20,
                      use_quadrupole=bool(o)).layers[0] for o in (0, 1)}

    report = {"n": args.n, "opening_mode": args.opening_mode, "thetas": {}}
    for theta in args.thetas:
        ll = tree.build_interaction_list(theta=theta, device=torch.device("cpu"),
                                         opening_mode=args.opening_mode)
        errors = {}
        for o in (0, 1):
            _fa, ft = layers[o].far_field_acceleration_and_tidal(tree, moments, pos, mass,
                                                                 theta=theta, interaction_list=ll)
            _na, nt = layers[o].near_leaf_acceleration_and_tidal(tree, pos, mass,
                                                                 theta=theta, interaction_list=ll)
            errors[o] = (nt + ft - exact_t).flatten(1).norm(dim=-1)
        floor = EPS32 * per_node_magnitudes(tree, moments, pos, mass, ll)

        order = torch.argsort(mag_self)
        deciles = torch.chunk(order, 10)
        print(f"\n=== n={args.n} theta={theta} ===")
        print(f"{'decile(by |T|)':>16} {'med |T|':>10} {'med err0':>11} {'med err1':>11} "
              f"{'err0/err1':>10} {'med floor':>11} {'err1<=floor':>12}")
        rows = []
        for k, idx in enumerate(deciles):
            e0, e1 = errors[0][idx], errors[1][idx]
            m, fl = mag_self[idx], floor[idx]
            med = lambda t: float(t.median().item())
            ratio = med(e0) / max(med(e1), 1e-30)
            frac = float((e1 <= fl).float().mean().item())
            rows.append({"decile": k, "median_absT": med(m), "median_err0": med(e0),
                         "median_err1": med(e1), "err0_over_err1": ratio,
                         "median_floor": med(fl), "frac_err1_below_floor": frac})
            print(f"{k:>16} {med(m):>10.3e} {med(e0):>11.3e} {med(e1):>11.3e} "
                  f"{ratio:>10.3f} {med(fl):>11.3e} {frac:>12.3f}")

        # Norm-weighted answer: which nodes carry the absolute error?
        e1 = errors[1]
        top = torch.topk(e1, 20).indices
        share = float(e1[top].norm().item() / e1.norm().item())
        print(f"top-20 nodes carry {share:.2%} of the p=1 absolute tidal error; "
              f"their err0/err1 = {float((errors[0][top].norm()/e1[top].norm()).item()):.3f} "
              f"(global ratio {float(errors[0].norm()/e1.norm()):.3f})")
        for k, idx in enumerate(deciles):
            rows[k]["share_of_top20"] = float((torch.isin(top, idx)).float().mean().item())
        report["thetas"][f"{theta:.2f}"] = {
            "deciles": rows,
            "top20_share": share,
            "top20_ratio": float((errors[0][top].norm() / e1[top].norm()).item()),
            "global_ratio": float((errors[0].norm() / e1.norm()).item()),
            "global_floor_ratio": float((floor.norm() / e1.norm()).item()),
        }
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
