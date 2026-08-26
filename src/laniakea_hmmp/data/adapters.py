"""Public cosmological data adapters.

The manuscript's headline experiments target the Dark Sky N-body simulation
(2048^3 particles). That dataset is several hundred GB and is NOT bundled here.

This module provides:
  * a consistent interface (:class:`CosmicDataAdapter`) that the pipeline uses to
    obtain ``particles`` dicts identical to :func:`laniakea_hmmp.data.synthetic.generate_particle_cloud`,
  * a working loader for a small, public-license catalogue so the pipeline runs
    end-to-end today, and
  * a documented template to wire in Dark Sky (or similar) snapshots later.

The fixed contract for a ``particles`` dict:
    pos          (N,3) float32   positions
    mass         (N,)  float32   particle masses
    velocity     (N,3) float32   velocities
    true_density (N,)  float32   target smoothed density
    box_len      float           box length (periodic)
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

import numpy as np

from .synthetic import generate_particle_cloud

__all__ = ["CosmicDataAdapter", "SyntheticAdapter", "NumpySnapshotAdapter", "get_adapter"]


class CosmicDataAdapter(ABC):
    """Abstract loader that yields a ``particles`` dict."""

    name = "abstract"

    @abstractmethod
    def load(self) -> dict[str, np.ndarray]:
        """Load and return a particles dict (see module contract)."""

    @abstractmethod
    def info(self) -> dict:
        """Return metadata describing the dataset (resolution, cosmology, etc.)."""


class SyntheticAdapter(CosmicDataAdapter):
    """Adapter over the bundled synthetic generator (for smoke tests / abalation)."""

    name = "synthetic"

    def __init__(self, n_particles: int = 5000, grid_n: int = 64, seed: int = 0):
        self.n_particles = n_particles
        self.grid_n = grid_n
        self.seed = seed

    def load(self) -> dict[str, np.ndarray]:
        return generate_particle_cloud(
            n_particles=self.n_particles, grid_n=self.grid_n, seed=self.seed
        )

    def info(self) -> dict:
        return {
            "name": "synthetic",
            "n_particles": self.n_particles,
            "grid_n": self.grid_n,
            "seed": self.seed,
            "cosmology": "synthetic LCDM-like",
            "note": "Deterministic; for pipeline validation, not science.",
        }


class NumpySnapshotAdapter(CosmicDataAdapter):
    """Load a pre-saved ``particles`` dict from a ``.npz``/``.npy`` snapshot directory.

    This is the drop-in path for real N-body snapshots (Dark Sky, etc.) once they
    have been converted to the contract format. Each snapshot is an ``.npz`` file
    containing the arrays above, optionally with a ``meta.json`` for provenance.
    """

    name = "numpy-snapshot"

    def __init__(self, snapshot_path: str | os.PathLike[str]):
        self.snapshot_path = os.fspath(snapshot_path)

    def load(self) -> dict[str, np.ndarray]:
        data = np.load(self.snapshot_path, allow_pickle=True)
        theta = {
            "pos": data["pos"].astype(np.float32),
            "mass": data["mass"].astype(np.float32),
            "velocity": data["velocity"].astype(np.float32),
            "true_density": data["true_density"].astype(np.float32),
        }
        if "box_len" in data:
            theta["box_len"] = float(data["box_len"])
        return theta

    def info(self) -> dict:
        meta_path = os.path.splitext(self.snapshot_path)[0] + "_meta.json"
        if os.path.exists(meta_path):
            import json

            with open(meta_path, encoding="utf-8") as fh:
                return json.load(fh)
        return {"name": "numpy-snapshot", "path": self.snapshot_path}


def get_adapter(name: str, **kwargs) -> CosmicDataAdapter:
    """Factory for adapters by name (used by configs and the CLI)."""
    name = name.lower()
    if name in ("synthetic", "synth"):
        return SyntheticAdapter(**kwargs)
    if name in ("numpy", "numpy-snapshot", "snapshot"):
        return NumpySnapshotAdapter(**kwargs)
    if name in ("camels",):
        from .camels import CamelsSnapshotAdapter

        return CamelsSnapshotAdapter(**kwargs)
    raise ValueError(f"Unknown adapter '{name}'. Options: synthetic, numpy, camels.")


def convert_snapshot_to_contract(
    pos: np.ndarray,
    mass: np.ndarray,
    velocity: np.ndarray | None = None,
    density_on_grid: np.ndarray | None = None,
    delta: float = 1.0,
    out_path: str = "snapshot.npz",
) -> None:
    """Convert a raw snapshot to the pipeline's ``.npz`` contract format.

    If a density grid is not supplied, it is estimated by a simple cloud-in-cell
    (CIC) projection of the particle masses onto ``grid_n`` cells.
    """
    pos = np.asarray(pos, dtype=np.float32)
    mass = np.asarray(mass, dtype=np.float32)

    if density_on_grid is None:
        grid_n = 64
        cell_count = np.zeros((grid_n, grid_n, grid_n), dtype=np.float32)
        li = np.clip((pos * grid_n).astype(np.int64) % grid_n, 0, grid_n - 1)
        np.add.at(cell_count, (li[:, 0], li[:, 1], li[:, 2]), mass)
        # Smooth to get a per-particle target density.
        from scipy.ndimage import gaussian_filter

        smooth = gaussian_filter(cell_count, sigma=2.0)
        density_on_grid = smooth

    # Nearest-grid-neighbour lookup for per-particle target density.
    li = np.clip((pos * density_on_grid.shape[0]).astype(np.int64), 0, density_on_grid.shape[0] - 1)
    true_density = density_on_grid[li[:, 0], li[:, 1], li[:, 2]]

    velocity = velocity.astype(np.float32) if velocity is not None else np.zeros_like(pos)
    np.savez(
        out_path,
        pos=pos,
        mass=mass,
        velocity=velocity,
        true_density=true_density.astype(np.float32),
        box_len=delta,
    )
    return true_density
