#!/usr/bin/env python
"""Generate a synthetic cosmic particle cloud + graph and save to disk.

Usage:
    python scripts/generate_data.py --n 5000 --out outputs/synthetic/n5000
"""

from __future__ import annotations

import argparse
import os

import numpy as np

from laniakea_hmmp.data.adapters import SyntheticAdapter
from laniakea_hmmp.data.graph import construct_cosmic_graph


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=5000, help="number of particles")
    ap.add_argument("--grid-n", type=int, default=64, help="field grid resolution")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=8, help="kNN graph degree")
    ap.add_argument("--radius", type=float, default=None, help="opt radius graph")
    ap.add_argument("--out", default="outputs/synthetic/n5000")
    args = ap.parse_args()

    particles = SyntheticAdapter(n_particles=args.n, grid_n=args.grid_n, seed=args.seed).load()
    graph = construct_cosmic_graph(particles, k=args.k, radius=args.radius)

    os.makedirs(args.out, exist_ok=True)
    np.savez(
        os.path.join(args.out, "particles.npz"),
        pos=particles["pos"],
        mass=particles["mass"],
        velocity=particles["velocity"],
        true_density=particles["true_density"],
        box_len=float(particles.get("box_len", 100.0)),
    )
    print(f"[data] wrote particles to {args.out}/particles.npz")
    print(f"[data] graph: {graph['edge_index'].shape[1]} edges over {particles['pos'].shape[0]} nodes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
