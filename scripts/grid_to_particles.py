#!/usr/bin/env python
"""Convert a CAMELS Multifield 3D density grid (.npy) into a particle point cloud and
build a cosmic graph, so HMMP (a particle/graph model) can be tested on a *different*
simulation / box (cross-scale / cross-simulator zero-shot generalisation).

The CMD grids are ``(N,N,N)`` overdensity (or Mtot) fields. We sample the grid into
particles: higher-density cells are over-sampled, each sample becomes a particle with
position at the cell coordinate and mass proportional to the cell density. This yields a
particle cloud that can be fed to ``construct_cosmic_graph`` and the HMMP model.

Usage:
    python scripts/grid_to_particles.py --grid path/to/Astrid_128.npy \
        --box 100.0 --n 100000 --out data_cache/cross_astrid.npz
"""
from __future__ import annotations

import argparse
import os

import numpy as np


def grid_to_particles(grid: np.ndarray, box_len: float, n_particles: int,
                      seed: int = 0) -> dict[str, np.ndarray]:
    """Sample a (N,N,N) density grid into ``n_particles`` particles.

    Positions are the cell centres (scaled to ``[0, box_len)``), mass proportional to the
    cell density. Cells with density <= 0 are skipped. This is an approximate
    "un-gridding" that turns a density field into a point cloud suitable for HMMP.
    """
    g = np.asarray(grid, dtype=np.float64)
    if g.ndim != 3:
        g = g[0] if g.ndim == 4 else g
    g = np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
    N = g.shape[0]
    # Flatten to (N^3,) cells; keep only positive-density cells.
    flat_density = g.reshape(-1)
    pos_mask = flat_density > 0
    ix = np.flatnonzero(pos_mask)
    dens = flat_density[pos_mask]
    if dens.sum() == 0:
        raise ValueError("grid has no positive-density cells")

    # Sampling probabilities proportional to cell density.
    prob = dens / dens.sum()
    rng = np.random.default_rng(seed)
    sample_cells = rng.choice(ix, size=n_particles, replace=True, p=prob)
    # Cell index -> (xi, yj, zk) in [0, N), then scale to [0, box_len).
    coords = np.stack(np.unravel_index(sample_cells, (N, N, N)), axis=-1).astype(np.float64)
    pos = (coords + 0.5) * (box_len / N)
    mass = flat_density[sample_cells].clip(1e-8, None)  # mass ~ density at the cell
    # Normalise to a positive on-scale value (density / global mean) + clamp so extreme
    # cells cannot produce 0/inf that would blow up log1p -> Infinity at eval time.
    dens_norm = mass / mass.mean()
    dens_norm = np.clip(dens_norm, 1e-6, 1e3)

    return {"pos": pos.astype(np.float32), "mass": mass.astype(np.float32),
            "velocity": np.zeros_like(pos, dtype=np.float32),
            "true_density": dens_norm.astype(np.float32), "box_len": float(box_len)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True, help="path to CMD .npy grid")
    ap.add_argument("--box", type=float, required=True, help="box length (Mpc/h), e.g. 100.0")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data_cache/cross_grid.npz")
    args = ap.parse_args()

    grid = np.load(args.grid)
    parts = grid_to_particles(grid, args.box, args.n, args.seed)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez(args.out, **parts)
    print(f"saved {args.out}: {parts['pos'].shape[0]} particles, box={args.box}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
