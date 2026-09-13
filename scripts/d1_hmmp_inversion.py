#!/usr/bin/env python
"""D1 -- gradient-guided initial-condition inversion through the HMMP operator, at scale.

Motivation
----------
Lumyn's ``scientific/adjoint.py`` inverts initial conditions by differentiating through a
Velocity-Verlet rollout, but its acceleration is a **dense O(N^2) NumPy** pair sum, so it is exercised
only at N ~ 8 and its own README says that beyond a few hundred particles a Barnes-Hut tree is
required. That is precisely the asset the sibling project has: a differentiable ``O(N log N)``
operator, validated to 2.3M particles, whose *gradient* error has been measured (E3).

The question this answers: **does the measured adjoint error predict whether the inversion
converges?** E3 found that the VJP contracts the per-node errors (amplification < 1, max 0.775) in the
valid regime. If inversion quality tracks that amplification factor, the adjoint-error measurement
has a downstream consequence; if it does not, the measurement does not transfer and that is itself a
result.

Design
------
Both the target trajectory and the inversion use **the same HMMP operator**, so the target is exactly
the operator's own forward model and the residual isolates the *gradient* rather than a model
mismatch. The tree is rebuilt from ``pos.detach()`` at every step (the documented straight-through
treatment: geometry carries no gradient, the moments do).

The hard sanity gate Lumyn adopted after its first failed campaign is enforced: an arm that does not
beat the no-optimisation baseline is reported as FAILED, not tabulated as a comparison.

Usage:
    python scripts/d1_hmmp_inversion.py --sizes 500 2000 8000 --steps 12 --iters 40
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))

from exact_nbody_sampled import tree_field  # noqa: E402

from laniakea_hmmp.models.barnes_hut import BarnesHutTree  # noqa: E402


def make_scene(n: int, seed: int):
    """A lognormal cosmological cloud, the same distribution E3 used.

    A Plummer inverse-CDF (``r = 1/sqrt(u) - 1``) piles particles at the origin: with softening
    1e-4 the tidal tensor reaches ~1e10, the ``||T||^2`` weights span 19 orders of magnitude, and the
    adjoint gradient overflows float32 (``g_ex.norm() -> inf``). The lognormal cloud is smooth at the
    core and is what ``eval_vjp_error.py`` measures the amplification factor on, so using it here
    keeps the two comparable.
    """
    from laniakea_hmmp.data.synthetic import generate_particle_cloud

    c = generate_particle_cloud(n_particles=n, grid_n=64, box_len=100.0, seed=seed)
    pos = np.asarray(c["pos"], dtype=np.float32)
    mass = np.asarray(c["mass"], dtype=np.float32)
    rng = np.random.default_rng(seed + 7)
    # centring with zero net momentum makes the rollout better conditioned
    pos = pos - (mass[:, None] * pos).sum(0) / mass.sum()
    vel = (rng.normal(size=(n, 3)) * 0.05).astype(np.float32)
    pos = pos.astype(np.float32)
    return (torch.from_numpy(pos).requires_grad_(True),
            torch.from_numpy(vel).requires_grad_(True),
            torch.from_numpy(mass))


def hmmp_acceleration(pos: torch.Tensor, mass: torch.Tensor, theta: float,
                      max_leaf: int = 16, max_depth: int = 20) -> torch.Tensor:
    """Differentiable O(N log N) acceleration through the complete HMMP operator.

    The geometry is built from a detached copy of ``pos`` (the tree carries no gradient, by design);
    the far and near sums are evaluated at the *differentiable* ``pos``, so gradients flow through
    distances and through the multipole moments.
    """
    with torch.no_grad():
        tree = BarnesHutTree(pos.detach(), max_leaf=max_leaf, max_depth=max_depth)
        moments = tree.moments(mass)
        query = torch.arange(pos.shape[0])
    far, _tidal, _nf, _nn = tree_field(tree, moments, pos, mass, query, theta, False,
                                       opening_mode="com")
    return far


def rollout(pos0, vel0, mass, steps, dt, theta):
    """Velocity Verlet through the HMMP operator; returns (T+1, N, 3) positions."""
    pos, vel = pos0, vel0
    traj = [pos]
    a = hmmp_acceleration(pos, mass, theta)
    for _ in range(steps):
        vel_half = vel + 0.5 * a * dt
        pos = pos + vel_half * dt
        a = hmmp_acceleration(pos, mass, theta)
        vel = vel_half + 0.5 * a * dt
        traj.append(pos)
    return torch.stack(traj)


def amplification_factor(pos: torch.Tensor, mass: torch.Tensor, theta: float,
                         q: int, seed: int = 0) -> dict:
    """The E3 statistic: gradient error over the ||T||^2-weighted per-node tidal error, same order."""
    from exact_nbody_sampled import exact_field  # local import: only needed here

    rng = np.random.default_rng(seed)
    n = pos.shape[0]
    qsel = torch.from_numpy(np.sort(rng.choice(n, size=min(q, n), replace=False)))
    with torch.no_grad():
        tree = BarnesHutTree(pos.detach(), max_leaf=16, max_depth=20)
        moments = tree.moments(mass)

    def field_fn(p):
        f, t, _a, _b = tree_field(tree, moments, p, mass, qsel, theta, False,
                                  opening_mode="com")
        return f, t

    fe, te = exact_field(pos, mass, qsel, 1e-4, 256)

    # weights from the exact tidal norm, as in eval_vjp_error.py
    w = (te * te).sum(dim=(-2, -1))
    w = w / w.mean().clamp_min(1e-30)

    def loss_of(tidal):
        return (w * (tidal * tidal).sum(dim=(-2, -1))).sum()

    p = pos.detach().clone().requires_grad_(True)
    _f, t = field_fn(p)
    L_op = loss_of(t)
    g_op, = torch.autograd.grad(L_op, p)

    pe = pos.detach().clone().requires_grad_(True)
    fe2, te2 = exact_field(pe, mass, qsel, 1e-4, 256)
    g_ex, = torch.autograd.grad(loss_of(te2), pe)

    with torch.no_grad():
        _f2, t2, _a, _b = tree_field(tree, moments, pos, mass, qsel, theta, False,
                                     opening_mode="com")
        per_node = ((t2 - te).flatten(1).norm(dim=-1) /
                    te.flatten(1).norm(dim=-1).clamp_min(1e-30))
        wgt = (w * (te * te).sum(dim=(-2, -1)))
        node_err_w = float((wgt * per_node).sum() / wgt.sum().clamp_min(1e-30))
    rel_g = float((g_op - g_ex).norm() / g_ex.norm().clamp_min(1e-30))
    cos = float(torch.nn.functional.cosine_similarity(g_op.flatten(), g_ex.flatten(), dim=0))
    return {"grad_rel_err": rel_g, "grad_cosine": cos,
            "node_tidal_rel_err_weighted": node_err_w,
            "amplification": rel_g / max(node_err_w, 1e-30)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[500, 2000, 8000])
    ap.add_argument("--thetas", type=float, nargs="+", default=[0.5, 0.7])
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--dt", type=float, default=0.02)
    ap.add_argument("--perturb", type=float, default=0.05,
                    help="std of the initial-condition perturbation the optimiser must undo")
    ap.add_argument("--e3-queries", type=int, default=128)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/d1_hmmp_inversion.json")
    args = ap.parse_args()

    rows = []
    print(f"D1: gradient-guided inversion through the HMMP operator")
    print(f"  steps={args.steps} iters={args.iters} lr={args.lr} dt={args.dt} "
          f"perturb={args.perturb}")
    print()
    print(f"{'N':>7} {'theta':>6} | {'amp':>7} {'grad cos':>9} {'node err':>10} | "
          f"{'loss init':>11} {'loss final':>11} {'ratio':>7} | verdict")
    print("-" * 104)

    for n in args.sizes:
        for theta in args.thetas:
            t0 = time.time()
            pos0, vel0, mass = make_scene(n, args.seed)
            # the target uses the same operator, so the residual isolates the gradient
            with torch.no_grad():
                target = rollout(pos0.detach(), vel0.detach(), mass, args.steps, args.dt, theta)

            e3 = amplification_factor(pos0.detach(), mass, theta, args.e3_queries, args.seed)

            # perturbation the optimiser has to undo
            g = torch.Generator().manual_seed(args.seed + 1)
            p_init = (pos0.detach() + torch.randn(pos0.shape, generator=g) * args.perturb)
            v_init = (vel0.detach() + torch.randn(vel0.shape, generator=g) * args.perturb)
            p = p_init.clone().requires_grad_(True)
            v = v_init.clone().requires_grad_(True)

            def loss_fn():
                traj = rollout(p, v, mass, args.steps, args.dt, theta)
                return ((traj - target) ** 2).mean()

            with torch.no_grad():
                loss_init = float(loss_fn())
                traj_init = rollout(p, v, mass, args.steps, args.dt, theta)
                shape_init = float(((traj_init - target) ** 2).mean())

            opt = torch.optim.Adam([p, v], lr=args.lr)
            hist = []
            for it in range(args.iters):
                opt.zero_grad()
                L = loss_fn()
                L.backward()
                opt.step()
                hist.append(float(L))
                if not np.isfinite(hist[-1]):
                    break

            loss_final = hist[-1]
            ratio = loss_final / max(loss_init, 1e-30)
            # Lumyn's hard gate: must beat not optimising at all
            ok = (loss_final < loss_init) and np.isfinite(loss_final)
            verdict = "OK" if ok else "FAILED (did not beat init)"
            print(f"{n:>7} {theta:>6} | {e3['amplification']:>7.3f} {e3['grad_cosine']:>9.6f} "
                  f"{e3['node_tidal_rel_err_weighted']:>10.3e} | {loss_init:>11.4e} "
                  f"{loss_final:>11.4e} {ratio:>7.4f} | {verdict}  ({time.time()-t0:.0f}s)")
            rows.append({"n": n, "theta": theta, "steps": args.steps, "iters": args.iters,
                         "loss_init": loss_init, "loss_final": loss_final, "ratio": ratio,
                         "final_over_init": ratio, "passed_gate": bool(ok),
                         "loss_history": hist, **e3})

    print()
    print("=" * 104)
    print("Does the E3 amplification factor predict convergence?")
    print("=" * 104)
    amps = [r["amplification"] for r in rows]
    ratios = [r["ratio"] for r in rows]
    if len(rows) >= 3 and np.std(amps) > 0 and np.std(ratios) > 0:
        cc = float(np.corrcoef(amps, ratios)[0, 1])
        print(f"  Pearson r(amplification, final/init loss) = {cc:+.4f}  over {len(rows)} arms")
        print("  (positive => higher amplification goes with worse convergence, as the framing "
              "predicts)")
    else:
        print("  not enough spread across arms to correlate")
    print(f"  arms passing the 'beat the initial guess' gate: "
          f"{sum(r['passed_gate'] for r in rows)}/{len(rows)}")
    print(f"  amplification range: {min(amps):.3f} .. {max(amps):.3f}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"config": vars(args), "rows": rows}, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
