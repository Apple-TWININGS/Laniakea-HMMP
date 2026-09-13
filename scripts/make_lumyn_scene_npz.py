#!/usr/bin/env python
"""Export a Lumyn physical preset scene as an .npz (pos, mass) for the sampled-validation harness.

Why this exists
---------------
The theta=0.70 centre-of-mass breakdown (see ``docs/PROVENANCE.md``, E1/E3) was measured on **random
lognormal clouds**. A centre-of-mass opening test fails when a query particle sits at or beside the
centre of mass of an admitted cell, which is a *configuration* property, not a property of theta
alone. Random clouds may therefore under- or over-sample the dangerous configurations.

Lumyn's ``scientific.presets`` provide dynamically developed scenes with exactly the structure the
failure needs -- deep, unequal central wells and close encounters:

    binary_star      mass ratio 3:1, separation 4     -> maximally unequal well
    galaxy_collision two spirals on close approach    -> transient deep encounters
    spiral_galaxy    exponential disk                 -> ordered, centrally concentrated
    globular_cluster Plummer-like sphere              -> concentrated, near-isotropic

If the failure onset moves to lower theta on these scenes than on a lognormal cloud, the finding
stops being a restatement of the classical theta < 1/sqrt(3) threshold (Salmon & Warren 1994) and
becomes a statement about settings production codes actually use. If it does not move, the
failure-mode line is a curiosity and should be dropped.

Usage:
    python scripts/make_lumyn_scene_npz.py --preset binary_star --n 400 --steps 20 \\
        --out data_cache/lumyn_binary_star.npz
    python scripts/make_lumyn_scene_npz.py --preset galaxy_collision --n 600 --steps 30 \\
        --out data_cache/lumyn_galaxy_collision.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_REPO, "src"))

# Lumyn sits beside this repository in the same GitHub account clone.
_DEFAULT_LUMYN = os.environ.get("LUMYN_PATH", os.path.abspath(os.path.join(_REPO, "..", "Lumyn")))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", required=True,
                    choices=["binary_star", "spiral_galaxy", "globular_cluster", "galaxy_collision"])
    ap.add_argument("--n", type=int, default=None, help="override the preset's particle count")
    ap.add_argument("--steps", type=int, default=30,
                    help="integration steps before export; a developed scene is the point")
    ap.add_argument("--dt", type=float, default=None, help="override the preset's timestep")
    ap.add_argument("--lumyn-path", default=_DEFAULT_LUMYN)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    if not os.path.isdir(args.lumyn_path):
        print(f"Lumyn not found at {args.lumyn_path!r}; pass --lumyn-path or set LUMYN_PATH")
        return 1
    sys.path.insert(0, args.lumyn_path)

    from lumyn.scientific import presets  # noqa: E402

    kwargs = {}
    if args.n is not None:
        kwargs["n_particles"] = args.n
    if args.dt is not None:
        kwargs["dt"] = args.dt

    params = presets.get(args.preset, **kwargs)
    traj, mass = params.run(steps=args.steps)

    pos = np.asarray(traj[-1], dtype=np.float32)
    mass = np.asarray(mass, dtype=np.float32).reshape(-1)
    if pos.shape[0] != mass.shape[0]:
        # Some presets return a (T+1, N, 3) trajectory whose last frame carries the particles;
        # if mass is per-frame, take the first row.
        mass = mass.reshape(pos.shape[0], -1)[:, 0].astype(np.float32)

    # ---- diagnostics that bear on the opening-criterion failure --------------------
    # The failure needs a query particle close to the mass centroid of some cell. Two cheap proxies:
    #   * how deep is the well (max single-particle mass share), and
    #   * how close do particles get (min inter-particle separation, in units of the box).
    span = float(np.max(pos.max(0) - pos.min(0)))
    d = np.linalg.norm(pos[:, None, :] - pos[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    min_sep = float(d.min())

    meta = {
        "preset": args.preset,
        "n": int(pos.shape[0]),
        "steps": args.steps,
        "trajectory_shape": list(np.asarray(traj).shape),
        "span": span,
        "mass_mean": float(mass.mean()),
        "mass_std": float(mass.std()),
        "mass_max_share": float(mass.max() / mass.sum()),
        "min_separation_frac_of_span": min_sep / max(span, 1e-30),
        "out": args.out,
    }
    h = hashlib.sha256()
    h.update(pos.tobytes())
    h.update(mass.tobytes())
    meta["pos_sha256"] = h.hexdigest()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, pos=pos, mass=mass, box_len=np.float32(span))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
