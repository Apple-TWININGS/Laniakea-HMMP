# -*- coding: utf-8 -*-
"""Give PM its due: against the peculiar field SMOOTHED at the mesh scale.

Bare PM smooths the source over a cell, so comparing it with an unsmoothed per-node force asks it for
structure it cannot represent. That is a real limitation of bare PM -- production codes pair it with a
short-range direct sum for exactly this reason -- but it should be shown, not asserted. So: sweep the
reference's softening and find the scale at which PM's error collapses. If it collapses at the cell
size, the residual against the unsmoothed reference is the short-range part, and PM's own accuracy is
the number at that scale.

Run:  python scripts/_diag_pm_smoothing.py
"""
import os
import sys

import numpy as np
import torch

ROOT = r"D:\my_projects\Laniakea-HMMP"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))

from eval_pm_baseline import cic_read, pm_solve            # noqa: E402
from exact_nbody_sampled import exact_field                # noqa: E402

npz = np.load(os.path.join(ROOT, "data_cache", "camels_2M3.npz"), allow_pickle=True)
box = float(npz["box_len"])
rng = np.random.default_rng(0)
N = 2_300_000
sel = np.sort(rng.choice(npz["pos"].shape[0], size=N, replace=False))
pos, mass = npz["pos"][sel].astype(np.float64), npz["mass"][sel].astype(np.float64)
qsel = np.sort(rng.choice(N, size=512, replace=False))
qp = pos[qsel]
rho_bar = mass.sum() / box ** 3

pos_t = torch.from_numpy(pos.astype(np.float32))
mass_t = torch.from_numpy(mass.astype(np.float32))
q_t = torch.from_numpy(qsel)

# the uniform-box field (M=128, grid-converged to <1%), computed once
m_u = 128
dx_u = box / m_u
idx = np.stack(np.meshgrid(*[np.arange(m_u)] * 3, indexing="ij"), -1).reshape(-1, 3)
ucells = (idx + 0.5) * dx_u
ucm = np.full(ucells.shape[0], rho_bar * dx_u ** 3)
a_uni = np.zeros((qp.shape[0], 3))
for j, x in enumerate(qp):
    d = ucells - x
    r2 = np.maximum((d * d).sum(-1), 1e-30)
    a_uni[j] = (ucm[:, None] * d * (r2 ** -1.5)[:, None]).sum(0)
print(f"uniform-box field: mean |a| = {np.linalg.norm(a_uni, axis=-1).mean():.3f}")


def rel(a, b):
    return float(np.linalg.norm(a - b, axis=-1).mean() / np.linalg.norm(b, axis=-1).mean())


print()
print("PM's force error against the PECULIAR reference at increasing smoothing")
print(f"{'eps':>7} {'|a_pec|':>9} " + " ".join(f"{'M='+str(m):>11}" for m in (64, 128, 256)))
pm_forces = {}
for m in (64, 128, 256):
    fg, _, _ = pm_solve(pos, mass, m, box, 1e-4)
    pm_forces[m] = cic_read(fg, qp, box)

for eps in (1e-4, 0.1, 0.2, 0.4, 0.8, 1.6):
    fe, _ = exact_field(pos_t, mass_t, q_t, eps, 256)
    fe_p = fe.double().numpy() - a_uni
    row = " ".join(f"{rel(pm_forces[m], fe_p):>11.3e}" for m in (64, 128, 256))
    print(f"{eps:>7.3g} {np.linalg.norm(fe_p, axis=-1).mean():>9.3f} {row}")

print()
print("cell sizes: M=64 -> 0.391, M=128 -> 0.195, M=256 -> 0.098")
print("if a column collapses when eps reaches its cell size, PM's own accuracy is that number and the")
print("residual at eps=0 is the sub-cell part a tree-PM short-range sum exists to supply.")
