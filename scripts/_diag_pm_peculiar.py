# -*- coding: utf-8 -*-
"""The uniform-box field, computed numerically, so "peculiar" means something exact.

The first attempt used (4 pi G rho/3) r, which is the field inside a uniform SPHERE (Gauss's law).
A cube is not a sphere, and this box is a cube, so that estimate was wrong and made the "peculiar"
magnitude come out larger than the total. The field of a uniform cube has to be integrated, which is
cheap on a grid.

With it, three things become measurable rather than argued:
  * the boundary-condition term this operator carries (isolated) and periodic PM drops (k=0);
  * PM's error against the PECULIAR reference, which is the only fair comparison;
  * whether PM's tidal trace is exactly that dropped term.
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


def uniform_box_field(q, m=64, box=box, rho=rho_bar):
    """The field at `q` of a uniform density filling the box, by summing cell point-masses."""
    dx = box / m
    idx = np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3)
    cells = (idx + 0.5) * dx
    cm = np.full(cells.shape[0], rho * dx ** 3)
    out = np.zeros((q.shape[0], 3))
    for j, x in enumerate(q):
        d = cells - x
        r2 = np.maximum((d * d).sum(-1), 1e-30)
        out[j] = (cm[:, None] * d * (r2 ** -1.5)[:, None]).sum(0)
    return out


a_uni = uniform_box_field(qp, m=64)
a_uni128 = uniform_box_field(qp, m=128)
print(f"uniform-box field: mean |a| = {np.linalg.norm(a_uni,axis=-1).mean():.3f} (M=64) vs "
      f"{np.linalg.norm(a_uni128,axis=-1).mean():.3f} (M=128) -> grid-converged to "
      f"{abs(np.linalg.norm(a_uni,axis=-1).mean()-np.linalg.norm(a_uni128,axis=-1).mean())/np.linalg.norm(a_uni128,axis=-1).mean():.3%}")
a_uni = a_uni128

pos_t = torch.from_numpy(pos.astype(np.float32))
mass_t = torch.from_numpy(mass.astype(np.float32))
fe, te = exact_field(pos_t, mass_t, torch.from_numpy(qsel), 1e-4, 256)
fe = fe.double().numpy()
fe_p = fe - a_uni
te_np = te.double().numpy()

M = lambda a: float(np.linalg.norm(a, axis=-1).mean())


def rel(a, b):
    return float(np.linalg.norm(a - b, axis=-1).mean() / np.linalg.norm(b, axis=-1).mean())


print()
print(f"|a_isolated|  (what this paper's operator returns) = {M(fe):8.3f}")
print(f"|a_uniform|   (the term periodic PM drops)         = {M(a_uni):8.3f}")
print(f"|a_peculiar|  (isolated - uniform)                 = {M(fe_p):8.3f}")
print(f"  -> the boundary-condition term is "
      f"{M(a_uni)/M(fe_p):.2f}x the peculiar force in this box, and "
      f"{M(a_uni)/M(fe):.2f}x the total the operator returns")
print()
print(f"{'mesh':>6} {'part/cell':>10} {'PM vs peculiar':>15} {'PM vs isolated':>15} "
      f"{'tidal(trace-rm)':>16} {'pm trace':>9}")
for m in (64, 128, 256):
    fg, tg, _ = pm_solve(pos, mass, m, box, 1e-4)
    f_pm = cic_read(fg, qp, box)
    T_pm = cic_read(tg, qp, box)
    tr = np.trace(T_pm, axis1=-2, axis2=-1)
    T_tr = T_pm - (tr / 3.0)[:, None, None] * np.eye(3)[None]
    print(f"{m:>6} {N/m**3:>10.3f} {rel(f_pm, fe_p):>15.3e} {rel(f_pm, fe):>15.3e} "
          f"{rel(T_tr.reshape(len(qp),-1), te_np.reshape(len(qp),-1)):>16.3e} {np.abs(tr).mean():>9.3f}")
print()
print(f"4 pi G rho_bar = {4*np.pi*rho_bar:.3f}: compare with PM's mean |trace| above")
