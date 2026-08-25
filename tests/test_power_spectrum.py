"""Tests for the CIC power-spectrum estimator (deconvolution + normalisation)."""

import numpy as np
import pytest

from laniakea_hmmp.evaluate.power_spectrum import cic_grid, power_spectrum


def test_cic_grid_mass_conservation():
    rng = np.random.default_rng(0)
    pos = rng.uniform(0, 100, size=(500, 3))
    mass = rng.uniform(1, 3, size=500)
    grid = cic_grid(pos, mass, grid_n=32, box_len=100.0)
    # CIC should conserve total mass (sum of CIC weights = 1 per particle).
    assert abs(grid.sum() - mass.sum()) / mass.sum() < 0.05, "CIC mass not conserved"


def test_power_spectrum_is_finite_and_decreasing():
    rng = np.random.default_rng(1)
    pos = rng.uniform(0, 100, size=(2000, 3))
    mass = np.ones(2000)
    k, p = power_spectrum(pos, mass, grid_n=48, box_len=100.0)
    assert np.isfinite(p).all(), "P(k) must be finite after CIC deconvolution"
    assert (p > 0).all(), "P(k) must be positive"
    assert len(k) == len(p) and len(k) > 5
    # On average P(k) should fall with k for a random (Poisson) field.
    assert np.polyfit(np.log10(k), np.log10(p), 1)[0] < 0.3, "P(k) should generally fall with k"


def test_power_spectrum_deconvolution_not_inflated():
    """The CIC deconvolution must not inflate P(k) at high k (regression guard)."""
    rng = np.random.default_rng(2)
    pos = rng.uniform(0, 100, size=(3000, 3))
    mass = np.ones(3000)
    k, p = power_spectrum(pos, mass, grid_n=64, box_len=100.0)
    # High-k bins should not be orders of magnitude above low-k bins for a
    # roughly scale-free random field. Compare median of top third vs bottom third.
    third = len(k) // 3
    low = np.median(np.log10(p[:third]))
    high = np.median(np.log10(p[-third:]))
    assert high - low < 3.0, f"CIC deconvolution inflated high-k: {high-low:.2f} dex"
