"""CAMELS N-body snapshot adapter.

Loads a real CAMELS (or IllustrisTNG-style) GADGET/HDF5 snapshot of dark-matter
particles and converts it into the pipeline's ``particles`` contract:

    pos          (N,3) float32   positions
    mass         (N,)  float32   particle masses
    velocity     (N,3) float32   velocities
    true_density (N,)  float32   target smoothed density  (CIC + gaussian smooth)
    box_len      float           periodic box length

The adapter:
  * opens the GADGET file with ``hdf5plugin`` (CAMELS uses BLOSC compression),
  * reads the dark-matter parttype (``PartType1``; ``PartType4``/others tolerated),
  * optionally **subsamples** to ``max_particles`` so large snapshots fit locally,
  * estimates a per-particle target density by CIC + smoothing, and
  * returns the contract dict (also saved as ``.npz`` for reuse).

Typical CAMELS path (L25n256, ~256^3 DM particles, single snapshot ~1.5-2.5 GB):
    Sims/IllustrisTNG/L25n256/CV/CV_14/snapshot_014.hdf5
"""

from __future__ import annotations

import os

import h5py
import hdf5plugin  # noqa: F401  (registers the BLOSC/GZIP filter)
import numpy as np

from .adapters import CosmicDataAdapter

__all__ = ["CamelsSnapshotAdapter", "load_gadget_particles", "estimate_density"]


def _first_key(group: h5py.Group, *candidates: str) -> str | None:
    """Return the first existing dataset name matching any candidate (case-insensitive within group)."""
    names = {n.lower(): n for n in group.keys()}
    for c in candidates:
        if c.lower() in names:
            return names[c.lower()]
    return None


def load_gadget_particles(
    snapshot_path: str,
    parttype: int = 1,
    max_particles: int | None = None,
    seed: int = 0,
    info: bool = True,
) -> dict[str, np.ndarray]:
    """Load dark-matter particles from a GADGET-format HDF5 snapshot.

    ``pos``/``vel``/``mass`` are returned in the simulation's internal units; the
    box size is read from ``/Header``. ``max_particles`` optionally subsamples.
    """
    path = os.fspath(snapshot_path)
    with h5py.File(path, "r") as f:
        header = f["Header"]
        # Box size and cosmology from the (possibly compound) header.
        box_len = _read_header_scalar(header, "BoxSize", 25.0)
        hubble = _read_header_scalar(header, "HubbleParam", 0.6774)
        omegam = _read_header_scalar(header, "Omega0", 0.3089)

        pt = f[f"PartType{parttype}"]
        pos_key = _first_key(pt, "Coordinates", "Position", "positions")
        vel_key = _first_key(pt, "Velocities", "Velocity", "velocities")
        mass_key = _first_key(pt, "Masses", "Mass", "masses") if "Masses" in pt else None

        pos = np.asarray(pt[pos_key], dtype=np.float64).reshape(-1, 3)
        vel = np.asarray(pt[vel_key], dtype=np.float64).reshape(-1, 3)

        if mass_key is not None:
            mass = np.asarray(pt[mass_key], dtype=np.float64).reshape(-1)
        else:
            # Equal-mass particles: read Header/MassTable.
            mass = np.full(len(pos), _read_writable_mass(header, parttype, pos.shape[0]))

        n = len(pos)
        if max_particles is not None and n > max_particles:
            rng = np.random.default_rng(seed)
            sel = rng.choice(n, size=max_particles, replace=False)
            pos = pos[sel]
            vel = vel[sel]
            mass = mass[sel]

        if info:
            print(
                f"[camels] {os.path.basename(path)}: {n} DM particles, "
                f"box={box_len:.3f} Mpc/h, Omega_m={omegam:.3f}, h={hubble:.3f}"
            )

    return {
        "pos": pos.astype(np.float32),
        "vel": vel.astype(np.float32),
        "mass": mass.astype(np.float32),
        "box_len": float(box_len),
        "hubble": float(hubble),
        "omegam": float(omegam),
    }


def _read_header_scalar(header: h5py.Group, name: str, default: float) -> float:
    """Read a scalar (or first element of an array) from a GADGET header."""
    for key in header.keys():
        if key.lower() == name.lower():
            v = np.asarray(header[key])
            return float(v.reshape(-1)[0])
    if name in header.attrs:
        v = np.asarray(header.attrs[name])
        return float(v.reshape(-1)[0])
    return default


def _read_writable_mass(header: h5py.Group, parttype: int, count: int) -> float:
    """Return the parttype mass from Header/MassTable if present, else 1.0."""
    if "MassTable" in header:
        mt = np.asarray(header["MassTable"]).reshape(-1)
        if parttype < len(mt):
            return float(mt[parttype])
    return 1.0


def estimate_density(
    pos: np.ndarray,
    mass: np.ndarray,
    grid_n: int = 64,
    box_len: float = 25.0,
    sigma: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """CIC-project particle masses to a grid, smooth, and return per-particle density.

    Returns ``(density_grid, per_particle_density)``.
    """
    grid_n = int(grid_n)
    cell = pos * grid_n / box_len  # continuous cell coordinate
    base = np.floor(cell).astype(np.int64) % grid_n
    frac = cell - np.floor(cell)

    grid = np.zeros((grid_n, grid_n, grid_n), dtype=np.float64)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (
                    (1 - frac[:, 0] if dx == 0 else frac[:, 0])
                    * (1 - frac[:, 1] if dy == 0 else frac[:, 1])
                    * (1 - frac[:, 2] if dz == 0 else frac[:, 2])
                )
                idx = (
                    (base[:, 0] + dx) % grid_n,
                    (base[:, 1] + dy) % grid_n,
                    (base[:, 2] + dz) % grid_n,
                )
                np.add.at(grid, idx, mass * w)

    from scipy.ndimage import gaussian_filter

    smooth = gaussian_filter(grid, sigma=sigma, mode="wrap")
    # Per-particle target density by nearest-grid lookup.
    li = np.clip(base, 0, grid_n - 1)
    per = smooth[li[:, 0], li[:, 1], li[:, 2]]
    return smooth, per


class CamelsSnapshotAdapter(CosmicDataAdapter):
    """Adapter over a CAMELS (GADGET/HDF5) dark-matter snapshot."""

    name = "camels"

    def __init__(
        self,
        snapshot_path: str | os.PathLike[str],
        parttype: int = 1,
        max_particles: int | None = None,
        grid_n: int = 64,
        sigma: float = 2.0,
        seed: int = 0,
        save_npz: str | None = None,
    ):
        self.snapshot_path = os.fspath(snapshot_path)
        self.parttype = parttype
        self.max_particles = max_particles
        self.grid_n = grid_n
        self.sigma = sigma
        self.seed = seed
        self.save_npz = save_npz

    def load(self) -> dict[str, np.ndarray]:
        part = load_gadget_particles(
            self.snapshot_path, parttype=self.parttype, max_particles=self.max_particles, seed=self.seed
        )
        pos, mass, vel = part["pos"], part["mass"], part["vel"]
        box_len = part["box_len"]

        # Normalise positions to [0, box_len) (some snapshots store [-box/2, box/2)).
        pos = np.mod(pos, box_len)

        _grid, per_density = estimate_density(pos, mass, grid_n=self.grid_n, box_len=box_len, sigma=self.sigma)
        true_density = (per_density / per_density.mean()).astype(np.float32)

        out = {
            "pos": pos.astype(np.float32),
            "mass": mass.astype(np.float32),
            "velocity": vel.astype(np.float32),
            "true_density": true_density,
            "box_len": box_len,
        }
        if self.save_npz:
            np.savez(
                self.save_npz,
                pos=pos.astype(np.float32),
                mass=mass.astype(np.float32),
                velocity=vel.astype(np.float32),
                true_density=true_density,
                box_len=box_len,
            )
            print(f"[camels] saved contract npz to {self.save_npz}")
        return out

    def info(self) -> dict:
        return {
            "name": "camels",
            "snapshot": self.snapshot_path,
            "parttype": self.parttype,
            "max_particles": self.max_particles,
            "grid_n": self.grid_n,
            "sigma": self.sigma,
            "cosmology": "CAMELS / IllustrisTNG L25n256 (Planck-like)",
        }
