"""Test the CAMELS GADGET/HDF5 snapshot adapter with a small synthetic file.

We build a tiny GADGET-style HDF5 (with BLOSC compression via hdf5plugin) that
mimics the CAMELS layout (Header + PartType1 with Coordinates/Velocities/Masses,
plus a MassTable), then verify load_gadget_particles, subsampling, box_len, and
per-particle density estimation.
"""
import os

import numpy as np
import pytest

# h5py and hdf5plugin come from the optional `[all]` extra, not from `[dev]`. Importing them at module
# scope aborted *collection* for the whole suite -- `pytest` exits 2 and reports nothing else -- so a
# reader who followed the README's CPU install (`pip install -e ".[dev]"`) could not run any test at
# all. Skipping this module instead costs one skip line and leaves the other 17 modules runnable.
#
# The result MUST be bound. `pytest.importorskip` imports the module and returns it but does not
# inject it into this namespace, so the original bare `pytest.importorskip("hdf5plugin", ...)` left
# `hdf5plugin` undefined and line 36 raised NameError. That failure was invisible in exactly the
# configuration the comment above optimises for: with no `hdf5plugin` the module skips, so the suite
# reads green and these four tests silently never run; only a reader who installed the full `[all]`
# extra sees them fail, and the traceback blames the environment. Found 2026-09-15 by running the
# suite in a venv that has `hdf5plugin`.
h5py = pytest.importorskip("h5py", reason="needs the [all] extra")
hdf5plugin = pytest.importorskip("hdf5plugin", reason="needs the [all] extra")

from laniakea_hmmp.data.camels import load_gadget_particles, estimate_density, CamelsSnapshotAdapter  # noqa: E402


def _write_snapshot(path: str, n: int = 500, box: float = 25.0, seed: int = 0, parttype: int = 1) -> str:
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0, box, size=(n, 3)).astype(np.float64)
    vel = rng.uniform(-1, 1, size=(n, 3)).astype(np.float64)
    mass = np.full(n, 1e9, dtype=np.float64)
    with h5py.File(path, "w") as f:
        hdr = f.create_group("Header")
        hdr.create_dataset("BoxSize", data=box)
        hdr.create_dataset("Omega0", data=0.3089)
        hdr.create_dataset("HubbleParam", data=0.6774)
        hdr.create_dataset("MassTable", data=np.zeros(6, dtype=np.float64))
        hdr["MassTable"][parttype] = 1e9
        pt = f.create_group(f"PartType{parttype}")
        pt.create_dataset("Coordinates", data=pos, **hdf5plugin.Blosc())
        pt.create_dataset("Velocities", data=vel, **hdf5plugin.Blosc())
        pt.create_dataset("Masses", data=mass, **hdf5plugin.Blosc())
    return path


def test_load_gadget_particles_reads_pos_vel_mass_box(tmp_path):
    p = _write_snapshot(str(tmp_path / "snap.hdf5"), n=500, box=25.0, seed=0)
    part = load_gadget_particles(p, parttype=1, max_particles=None, info=False)
    assert part["pos"].shape == (500, 3)
    assert part["vel"].shape == (500, 3)
    assert part["mass"].shape == (500,)
    assert abs(part["box_len"] - 25.0) < 1e-4
    assert abs(part["mass"][0] - 1e9) < 1


def test_load_subsamples_to_max(tmp_path):
    p = _write_snapshot(str(tmp_path / "snap.hdf5"), n=1000, box=25.0, seed=1)
    part = load_gadget_particles(p, parttype=1, max_particles=300, seed=0, info=False)
    assert part["pos"].shape[0] == 300


def test_estimate_density_shape_and_positivity(tmp_path):
    p = _write_snapshot(str(tmp_path / "snap.hdf5"), n=800, box=25.0, seed=2)
    part = load_gadget_particles(p, parttype=1, info=False)
    grid, per = estimate_density(part["pos"], part["mass"], grid_n=16, box_len=25.0, sigma=1.5)
    assert grid.shape == (16, 16, 16)
    assert per.shape == (800,)
    assert np.isfinite(per).all()
    assert (per > 0).all()


def test_camels_adapter_returns_contract(tmp_path):
    p = _write_snapshot(str(tmp_path / "snap.hdf5"), n=400, box=25.0, seed=3)
    ad = CamelsSnapshotAdapter(p, max_particles=200, grid_n=16, sigma=1.5)
    out = ad.load()
    assert out["pos"].shape == (200, 3)
    assert out["velocity"].shape == (200, 3)
    assert out["mass"].shape == (200,)
    assert out["true_density"].shape == (200,)
    assert "box_len" in out
