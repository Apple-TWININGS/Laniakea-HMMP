# -*- coding: utf-8 -*-
"""Solver control: a smooth analytic density, where PM should be nearly exact.

Everything so far used the real snapshot, where the per-node acceleration is dominated by sub-cell
structure and PM's error never falls below ~50% no matter how the reference is smoothed. Before
reporting that as a property of the method, rule out the solver: deposit an analytic single-mode
density directly on the grid (no particles at all), where the force is known in closed form.

For rho = rho_bar [1 + A cos(k x)] with k = 2 pi / box:
    phi = -(4 pi G rho_bar A / k^2) cos(k x),   a_x = -d phi/dx = -(4 pi G rho_bar A / k) sin(k x)
so a_x at the cell centres is known exactly.

Run:  python scripts/_diag_pm_smooth.py
"""
import os
import sys

import numpy as np

ROOT = r"D:\my_projects\Laniakea-HMMP"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from eval_pm_baseline import cic_read, pm_solve    # noqa: E402

box = 25.0
rho_bar = 1.0
A = 0.1
for kx_mode in (1, 2, 4, 8):
    k = 2.0 * np.pi * kx_mode / box
    for m in (64, 128):
        dx = box / m
        xc = (np.arange(m) + 0.5) * dx
        X = xc[:, None, None]
        rho = rho_bar * (1.0 + A * np.cos(k * X)) * np.ones((m, m, m))
        # pm_solve expects particles; call the solver on a grid we build ourselves instead, so the
        # density is exact and no deposition enters. Reproduce the solve inline.
        k1 = 2.0 * np.pi * np.fft.fftfreq(m, d=dx)
        kxv, kyv, kzv = np.meshgrid(k1, k1, k1, indexing="ij")
        k2 = ((2 - 2 * np.cos(kxv * dx)) + (2 - 2 * np.cos(kyv * dx))
              + (2 - 2 * np.cos(kzv * dx))) / dx ** 2
        k2[0, 0, 0] = np.inf
        phi = np.fft.ifftn(-4.0 * np.pi * np.fft.fftn(rho) / k2).real
        ax = -(np.roll(phi, -1, axis=0) - np.roll(phi, 1, axis=0)) / (2 * dx)
        # analytic value at the cell centres along the x axis
        exact = -(4.0 * np.pi * rho_bar * A / k) * np.sin(k * xc)
        got = ax[:, m // 2, m // 2]
        err = np.abs(got - exact).max() / np.abs(exact).max()
        print(f"  mode {kx_mode}  M={m:>4}  max |a_PM - a_analytic| / max|a_analytic| = {err:.3e}")
print()
print("these should be ~1e-2 or smaller: a resolved single mode is what PM is designed for.")
