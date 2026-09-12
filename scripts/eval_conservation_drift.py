#!/usr/bin/env python
"""Does a Barnes-Hut operator conserve momentum and energy over a real integration?

Why this is the physics section and not more numerical analysis
--------------------------------------------------------------
Everything else in this paper asks "how far is the approximate field from the true one?". This
asks a different question: **is the approximate field a conservative force field at all?** The two
are not the same, and the second is what an integration actually feels.

The exact pairwise force is antisymmetric between every pair, so it conserves momentum to machine
precision, and it is the gradient of a potential, so it conserves energy. The operator breaks both,
and for a structural reason rather than an accuracy reason: the near field is still pairwise
(antisymmetric, exact), but the far field replaces a cell by a point at its centre of mass, so
particle i feels the cell while the reaction on the cell's members is never applied. Momentum is
therefore not conserved *by construction*, and the force field is not the gradient of any potential,
so no symplectic integrator can conserve energy for it either.

Why anyone should care
----------------------
This is the quantity a downstream validation actually measures. A conservation-law critic -- the
kind used to filter physically implausible generated trajectories -- does not know about truncation
errors; it sees momentum and energy drift and calls it non-physical. This script measures how much
of that drift this operator produces, and how the multipole order and the opening angle move it.

    python scripts/eval_conservation_drift.py --n 2000 --steps 200
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from laniakea_hmmp.models.barnes_hut import BarnesHutTree  # noqa: E402
from laniakea_hmmp.models.hmmp import HMMPLayer  # noqa: E402


def exact_force(pos, mass, eps, chunk=512):
    """Pairwise force, chunked. Self term excluded by masking r2 to inf."""
    n = pos.shape[0]
    out = torch.empty(n, 3, dtype=pos.dtype)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        d = pos.unsqueeze(0) - pos[a:b].unsqueeze(1)
        r2 = (d * d).sum(-1) + eps ** 2
        r2[torch.arange(b - a), torch.arange(a, b)] = float("inf")
        out[a:b] = (mass.unsqueeze(0).unsqueeze(-1) * d * (r2.rsqrt() ** 3).unsqueeze(-1)).sum(1)
    return out


def tree_force(pos, mass, theta, p, max_leaf, max_depth, size_pad):
    """The HMMP operator: rebuilt tree and interaction list at every call, as an integration forces."""
    center = pos.mean(0).detach()
    size = float((pos.max(0).values - pos.min(0).values).max().item()) * size_pad
    tree = BarnesHutTree(pos.detach().cpu(), center=center.detach().cpu(), size=size,
                         max_leaf=max_leaf, max_depth=max_depth)
    mo = tree.moments(mass.detach().cpu())
    ll = tree.build_interaction_list(theta=theta, device=pos.device)
    layer = HMMPLayer(node_dim=2, hidden_dim=8, use_quadrupole=bool(p), far_batch=1 << 20)
    far = layer.far_field_acceleration(tree, mo, pos, mass, theta=theta, interaction_list=ll)
    leaf = layer.near_leaf_acceleration(tree, pos, mass, theta=theta, interaction_list=ll)
    return leaf + far


def potential_energy(pos, mass, eps, chunk=512):
    n = pos.shape[0]
    tot = 0.0
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        d = pos.unsqueeze(0) - pos[a:b].unsqueeze(1)
        r2 = (d * d).sum(-1) + eps ** 2
        r2[torch.arange(b - a), torch.arange(a, b)] = float("inf")
        w = mass.unsqueeze(0) * mass[a:b].unsqueeze(1) / r2.sqrt()
        tot += float(w.sum().item())
    return -0.5 * tot          # each pair counted twice


def virial_velocities(pos, mass, eps, ratio, seed=0):
    """Velocities giving |T/W| = ratio, random directions: a bound, non-collapsing start.

    The net momentum is removed afterwards. Without that, every engine carries the same large
    |sum m v| from the initial condition and the momentum metric measures a conserved constant
    rather than the operator's violation of it -- the mistake this script made in its first run,
    where all three engines "conserved" momentum to three digits because they were all drifting.
    """
    W = potential_energy(pos, mass, eps)
    KE_target = ratio * abs(W)
    rng = np.random.default_rng(seed)
    v = torch.from_numpy(rng.normal(size=(pos.shape[0], 3))).to(pos.dtype)
    v = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    live = 0.5 * (mass.unsqueeze(-1) * v * v).sum()
    v = v * math.sqrt(KE_target / max(float(live.item()), 1e-30))
    v = v - (mass.unsqueeze(-1) * v).sum(0) / mass.sum()      # zero net momentum
    return v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=None, help="use this snapshot; default is the synthetic cloud")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--virial", type=float, default=0.5)
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--max-leaf", type=int, default=8)
    ap.add_argument("--max-depth", type=int, default=20)
    ap.add_argument("--size-pad", type=float, default=1.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/conservation_drift.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    if args.npz:
        data = np.load(args.npz, allow_pickle=True)
        rng = np.random.default_rng(args.seed)
        n_tot = data["pos"].shape[0]
        n = min(args.n, n_tot)
        sel = np.sort(rng.choice(n_tot, size=n, replace=False))
        pos = torch.from_numpy(data["pos"][sel].astype(np.float32))
        mass = torch.from_numpy(data["mass"][sel].astype(np.float32))
        label = "camels"
    else:
        from laniakea_hmmp.data.synthetic import generate_particle_cloud
        c = generate_particle_cloud(n_particles=args.n, grid_n=32, seed=args.seed)
        pos = torch.from_numpy(c["pos"]).float()
        mass = torch.from_numpy(c["mass"]).float()
        label = "synthetic"
    pos = pos - (mass[:, None] * pos).sum(0) / mass.sum()      # centre of mass at the origin

    vel = virial_velocities(pos, mass, args.softening, args.virial, seed=args.seed)
    E0 = 0.5 * float((mass.unsqueeze(-1) * vel * vel).sum()) + potential_energy(pos, mass, args.softening)
    vscale = float(vel.norm(dim=-1).mean())
    print(f"[{label}] n={pos.shape[0]} steps={args.steps} dt={args.dt} theta={args.theta} "
          f"softening={args.softening}")
    print(f"  initial: |T/W| = {args.virial}, mean |v| = {vscale:.4g}, E0 = {E0:.6g}")

    p0 = float((mass.unsqueeze(-1) * vel).sum(0).norm().item())
    print(f"  initial |sum m v| = {p0:.3e} (should be ~0)")

    engines = [("exact", lambda q: exact_force(q, mass, args.softening)),
               ("tree_p0", lambda q: tree_force(q, mass, args.theta, 0, args.max_leaf,
                                                args.max_depth, args.size_pad)),
               ("tree_p1", lambda q: tree_force(q, mass, args.theta, 1, args.max_leaf,
                                                args.max_depth, args.size_pad))]
    out = {"n": int(pos.shape[0]), "steps": args.steps, "dt": args.dt, "theta": args.theta,
           "softening": args.softening, "virial": args.virial, "E0": E0, "runs": {}}

    for name, force in engines:
        q = pos.clone()
        v = vel.clone()
        t0 = time.time()
        pmom, edrift, com, tser = [], [], [], []
        # leapfrog KDK
        a = force(q)
        for k in range(1, args.steps + 1):
            v = v + 0.5 * args.dt * a
            q = q + args.dt * v
            a = force(q)
            v = v + 0.5 * args.dt * a
            pm = float((mass.unsqueeze(-1) * v).sum(0).norm().item())
            E = 0.5 * float((mass.unsqueeze(-1) * v * v).sum()) + potential_energy(q, mass, args.softening)
            pmom.append(pm)
            edrift.append(abs(E - E0) / max(abs(E0), 1e-30))
            com.append(float(((mass[:, None] * q).sum(0) / mass.sum()).norm().item()))
            tser.append(k)
            if k % max(1, args.steps // 5) == 0:
                print(f"  {name:8s} step {k:4d}/{args.steps}: |sum mv|={pm:.4e}  "
                      f"|dE/E0|={edrift[-1]:.4e}  |com|={com[-1]:.4e}")
        out["runs"][name] = {
            "momentum_final": pmom[-1], "momentum_max": max(pmom),
            "energy_drift_final": edrift[-1], "energy_drift_max": max(edrift),
            "com_drift_final": com[-1],
            "momentum_series_every10": pmom[::10], "energy_series_every10": edrift[::10],
            "wall_clock_s": time.time() - t0,
        }
        print(f"  -> {name}: final |sum mv| = {pmom[-1]:.4e}, |dE/E0| = {edrift[-1]:.4e}, "
              f"|com| = {com[-1]:.4e}   ({time.time()-t0:.0f}s)")

    print(f"\nnormalising to the exact-force run (which cannot do better than round-off):")
    ref = out["runs"]["exact"]
    for name in ("tree_p0", "tree_p1"):
        r = out["runs"][name]
        print(f"  {name}: momentum {r['momentum_final']/max(ref['momentum_final'],1e-30):.3g}x the "
              f"exact run, energy {r['energy_drift_final']/max(ref['energy_drift_final'],1e-30):.3g}x")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
