"""Regression tests for the node-feature construction in ``src/laniakea_hmmp/data/graph.py``.

These encode two defects that actually shipped and invalidated a set of experiments:

  * the first feature was ``log1p(true_density)`` -- *bit-identical* to the regression
    target built by ``train_real*.py`` -- so a model that copied feature 0 scored MSE 0;
  * the second feature was a *global* constant, because ``velocity.std(dim=0)`` was
    reduced over all particles and then broadcast to every node.

Both are silent: training runs, losses fall, and the numbers look plausible. The tests
below fail loudly if either returns.
"""

from __future__ import annotations

import numpy as np
import torch

from laniakea_hmmp.data.graph import construct_cosmic_graph, local_velocity_dispersion


def _particles(n: int = 400, seed: int = 0, *, velocity=None):
    rng = np.random.default_rng(seed)
    pos = rng.uniform(0.0, 25.0, size=(n, 3)).astype(np.float32)
    mass = np.full(n, 0.01, dtype=np.float32)
    if velocity is None:
        velocity = rng.normal(0.0, 300.0, size=(n, 3)).astype(np.float32)
    # A target that is deliberately *uncorrelated* with the kinematics, so any
    # perfect correlation between a feature and this target is a leak, not physics.
    true_density = rng.uniform(1e-3, 1.0, size=n).astype(np.float32)
    return {"pos": pos, "mass": mass, "velocity": velocity,
            "true_density": true_density, "box_len": 25.0}


def test_features_do_not_reproduce_the_regression_target():
    """The leak: feature 0 must not equal log1p(true_density)."""
    p = _particles()
    g = construct_cosmic_graph(p, k=8)
    target = torch.log1p(torch.from_numpy(p["true_density"]).float())

    mse = torch.nn.functional.mse_loss(g["x"][:, 0], target).item()
    assert mse > 1e-3, (
        f"feature 0 reproduces the target to MSE {mse:.3e}; the answer is in the input"
    )
    corr = torch.corrcoef(torch.stack([g["x"][:, 0], target]))[0, 1].abs().item()
    assert corr < 0.99, f"feature 0 correlates with the target at |r|={corr:.6f}"


def test_no_feature_column_is_a_global_constant():
    """The broadcast bug: every feature column must vary across nodes."""
    p = _particles()
    g = construct_cosmic_graph(p, k=8)
    for col in range(g["x"].shape[1]):
        s = g["x"][:, col]
        assert s.std().item() > 0.0, (
            f"feature column {col} is constant ({s[0].item():.6f}); it carries no information"
        )
        assert s.max().item() > s.min().item()


def test_local_velocity_dispersion_is_local_not_global():
    """Two clusters with different internal dispersion must get different values."""
    rng = np.random.default_rng(1)
    n = 200
    # Cluster A: tight internal velocities (low dispersion). Cluster B: wide.
    vel = np.concatenate([
        rng.normal(0.0, 1.0, size=(n, 3)),
        rng.normal(0.0, 500.0, size=(n, 3)),
    ]).astype(np.float32)
    pos = np.concatenate([
        rng.uniform(0.0, 3.0, size=(n, 3)),
        rng.uniform(20.0, 23.0, size=(n, 3)),
    ]).astype(np.float32)
    mass = np.full(2 * n, 0.01, dtype=np.float32)
    true_density = rng.uniform(1e-3, 1.0, size=2 * n).astype(np.float32)

    g = construct_cosmic_graph(
        {"pos": pos, "mass": mass, "velocity": vel,
         "true_density": true_density, "box_len": 25.0},
        k=8,
    )
    disp = g["x"][:, 1]
    tight = disp[:n].mean().item()
    wide = disp[n:].mean().item()
    assert wide > 50.0 * tight, f"dispersion is not local: tight={tight:.4f} wide={wide:.4f}"


def test_local_velocity_dispersion_vanishes_for_rigid_body_motion():
    """Uniform velocity field => zero dispersion everywhere."""
    vel = torch.full((50, 3), 12.5)
    src = torch.arange(50).repeat(4)
    dst = (torch.arange(50).repeat(4) + torch.arange(4).repeat_interleave(50) + 1) % 50
    disp = local_velocity_dispersion(vel, torch.stack([src, dst]))
    assert disp.shape == (50, 1)
    assert torch.allclose(disp, torch.zeros_like(disp), atol=1e-5)


def test_local_velocity_dispersion_handles_isolated_nodes():
    """A node with no edges must still get a finite (zero) value, not NaN."""
    vel = torch.randn(10, 3)
    empty = torch.zeros((2, 0), dtype=torch.long)
    disp = local_velocity_dispersion(vel, empty)
    assert torch.isfinite(disp).all()
    assert torch.allclose(disp, torch.zeros_like(disp), atol=1e-6)


def test_features_are_finite_and_non_negative():
    p = _particles()
    g = construct_cosmic_graph(p, k=8)
    assert g["x"].shape == (400, 2)
    assert torch.isfinite(g["x"]).all()
    assert (g["x"] >= 0).all()
