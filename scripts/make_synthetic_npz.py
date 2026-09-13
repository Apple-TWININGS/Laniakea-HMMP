#!/usr/bin/env python
"""Build a synthetic cosmological particle cloud in the .npz layout the sampled-validation
scripts expect: ``pos`` (N,3) float32 and ``mass`` (N,) float32.

Why this exists
---------------
``scripts/eval_vjp_error.py`` and ``scripts/exact_nbody_sampled.py`` both take
``--npz data_cache/camels_2M3.npz``. That is the real CAMELS L25n256 snapshot, which is **not**
in the repository (``data_cache/`` is gitignored and the file lives on the GPU box). This script
produces a stand-in carrying the same keys, from the repository's own generator, so those
scripts are runnable without the 2.3M snapshot.

Caveat to keep attached to any number produced from it
------------------------------------------------------
The cloud is **clustered** -- particles are importance-sampled in proportion to local density --
so the mass column varies. The real CAMELS subsample is recorded in ``docs/HANDOFF.md`` §1a as
**equal-mass** (``mass_std = 0.0``). Pass ``--equal-mass`` to match that exactly; the default
keeps the generator's density-proportional masses, which is the more general test.

Provenance
----------
Generator: ``laniakea_hmmp.data.synthetic.generate_particle_cloud`` (deterministic given --seed).

Usage:
    python scripts/make_synthetic_npz.py --n 100000 --grid-n 128 \\
        --out data_cache/synthetic_n100000.npz
    python scripts/make_synthetic_npz.py --n 100000 --equal-mass \\
        --out data_cache/synthetic_eqm_n100000.npz
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))

from laniakea_hmmp.data.synthetic import generate_particle_cloud  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--grid-n", type=int, default=128)
    ap.add_argument("--box-len", type=float, default=100.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--equal-mass", action="store_true",
                    help="force mass=1 everywhere, matching the real CAMELS subsample")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cloud = generate_particle_cloud(
        n_particles=args.n, grid_n=args.grid_n, box_len=args.box_len, seed=args.seed
    )
    pos = np.asarray(cloud["pos"], dtype=np.float32)
    mass = np.asarray(cloud["mass"], dtype=np.float32)
    if args.equal_mass:
        mass = np.ones_like(mass)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, pos=pos, mass=mass)

    # A content hash so a downstream number can be tied to the exact particle set that made it.
    h = hashlib.sha256()
    h.update(pos.tobytes())
    h.update(mass.tobytes())

    meta = {
        "out": args.out,
        "n": int(pos.shape[0]),
        "grid_n": args.grid_n,
        "box_len": args.box_len,
        "seed": args.seed,
        "equal_mass": bool(args.equal_mass),
        "mass_std": float(mass.std()),
        "mass_mean": float(mass.mean()),
        "pos_sha256": h.hexdigest(),
    }
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
