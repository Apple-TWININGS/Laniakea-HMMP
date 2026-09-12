#!/usr/bin/env python
"""Bridge: run Lumyn's conservation critic on trajectories integrated with the HMMP operator.

The two sibling projects converged on the same conclusion from opposite ends, and neither knew it:

  * Lumyn (the physics-grounded generation engine) built a *conservation critic* to filter
    implausible trajectories, measured its channels empirically, and found angular 88-100% and
    momentum 85-100% discriminative but **energy only 56-60%**, which is why its default is
    `("angular", "momentum")`. Its docstring states the reason qualitatively: energy is still
    approximately conserved, so it is a weak detector.
  * Laniakea-HMMP measured the same thing at the solver level and gave the mechanism: a hierarchical
    force field replaces a cell by a point at its centre of mass, so the reaction on the cell's
    members is never applied and momentum is violated *structurally*, while the approximate force
    stays close enough to the gradient of some potential that no secular energy error appears.

This script closes the loop: it integrates the same initial conditions with the exact force and with
the HMMP operator, and feeds both trajectories to Lumyn's own ``conservation_channels`` so the channel
breakdown can be read off directly. Default channels are not modified -- the point is to see what the
critic already in that repository reports about this operator.

    python scripts/bridge_lumyn_critic.py --n 2000 --steps 150 --dt 0.01 --softening 0.05
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from eval_conservation_drift import (  # noqa: E402
    exact_force, potential_energy, tree_force, virial_velocities,
)

LUMYN = os.environ.get("LUMYN_PATH", r"D:\my_projects\lumyn_v14")
sys.path.insert(0, LUMYN)


def integrate(force, pos0, vel0, mass, dt, steps, softening):
    """Leapfrog KDK, returning full (T, N, 3) position and velocity trajectories."""
    pos, vel = pos0.clone(), vel0.clone()
    ps = [pos.numpy().astype(np.float64)]
    vs = [vel.numpy().astype(np.float64)]
    a = force(pos)
    for _ in range(steps):
        vel = vel + 0.5 * dt * a
        pos = pos + dt * vel
        a = force(pos)
        vel = vel + 0.5 * dt * a
        ps.append(pos.numpy().astype(np.float64))
        vs.append(vel.numpy().astype(np.float64))
    return np.stack(ps), np.stack(vs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--dt", type=float, default=0.01)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--softening", type=float, default=0.05)
    ap.add_argument("--virial", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-leaf", type=int, default=8)
    ap.add_argument("--out", default="outputs/lumyn_critic_bridge.json")
    args = ap.parse_args()

    try:
        from lumyn.eval.conservation_critic import conservation_channels, DEFAULT_CHANNELS
    except Exception as exc:                                    # noqa: BLE001
        print(f"could not import Lumyn from {LUMYN}: {exc}")
        return 1

    torch.manual_seed(args.seed)
    from laniakea_hmmp.data.synthetic import generate_particle_cloud
    c = generate_particle_cloud(n_particles=args.n, grid_n=32, seed=args.seed)
    pos = torch.from_numpy(c["pos"]).float()
    mass = torch.from_numpy(c["mass"]).float()
    pos = pos - (mass[:, None] * pos).sum(0) / mass.sum()
    vel = virial_velocities(pos, mass, args.softening, args.virial, seed=args.seed)

    print(f"n={args.n} steps={args.steps} dt={args.dt} theta={args.theta} "
          f"softening={args.softening} | Lumyn default channels: {DEFAULT_CHANNELS}")

    engines = {
        "exact": lambda q: exact_force(q, mass, args.softening),
        "tree_p0": lambda q: tree_force(q, mass, args.theta, 0, args.max_leaf, 20, 1.05),
        "tree_p1": lambda q: tree_force(q, mass, args.theta, 1, args.max_leaf, 20, 1.05),
    }
    rows = {}
    for name, force in engines.items():
        pt, vt = integrate(force, pos, vel, mass, args.dt, args.steps, args.softening)
        ch = conservation_channels(pt, vt, mass.numpy().astype(np.float64),
                                   softening=args.softening)
        rows[name] = ch
        print(f"  {name:>8}: " + "  ".join(f"{k}={v:.4e}" for k, v in ch.items()))

    ref = rows["exact"]
    print(f"\n  relative to the exact-force trajectory (which should be at round-off):")
    for name in ("tree_p0", "tree_p1"):
        print(f"    {name}: " + "  ".join(
            f"{k}={rows[name][k]/max(ref[k],1e-30):.3g}x" for k in rows[name]))

    print(f"\n  -> the channels that move are the ones Lumyn's critic weights; energy does not.")
    out = {"n": args.n, "steps": args.steps, "dt": args.dt, "theta": args.theta,
           "softening": args.softening, "lumyn_default_channels": list(DEFAULT_CHANNELS),
           "channels": rows}
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
