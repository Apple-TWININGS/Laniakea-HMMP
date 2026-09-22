# -*- coding: utf-8 -*-
"""How much of the paper's FORCE accuracy is the isolated convention flattering it?

The disclosure added to section 4.6 says the box's own uniform background is 2.3x the peculiar field
and 0.87x the total the operator returns. If that is right, then the relative force error measured
against the isolated sum is measured against a large, smooth, easy-to-represent signal -- and the
number that a periodic cosmology code cares about is the error against the peculiar field, which
divides the same absolute error by a much smaller magnitude.

This measures the factor. Tidal is expected to be unaffected (the background's gradient is a constant
isotropic tensor).

Run:  python scripts/_diag_isolated_convention.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = r"D:\my_projects\Laniakea-HMMP"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))

from exact_nbody_sampled import exact_field, tree_field            # noqa: E402
from laniakea_hmmp.models.barnes_hut import BarnesHutTree          # noqa: E402

npz = np.load(os.path.join(ROOT, "data_cache", "camels_2M3.npz"), allow_pickle=True)
box = float(npz["box_len"])
rng = np.random.default_rng(0)
N = 2_300_000
Q = 1024
sel = np.sort(rng.choice(npz["pos"].shape[0], size=N, replace=False))
pos = npz["pos"][sel].astype(np.float64)
mass = npz["mass"][sel].astype(np.float64)
qsel = np.sort(rng.choice(N, size=Q, replace=False))
qp = pos[qsel]
rho_bar = mass.sum() / box ** 3

pos_t = torch.from_numpy(pos.astype(np.float32))
mass_t = torch.from_numpy(mass.astype(np.float32))
q_t = torch.from_numpy(qsel)

# the uniform-box field, by summation over a converged grid (the cube, not the sphere formula)
m_u = 128
dx_u = box / m_u
uidx = np.stack(np.meshgrid(*[np.arange(m_u)] * 3, indexing="ij"), -1).reshape(-1, 3)
ucells = (uidx + 0.5) * dx_u
ucm = np.full(ucells.shape[0], rho_bar * dx_u ** 3)
a_uni = np.zeros((qp.shape[0], 3))
for j in range(qp.shape[0]):
    d = ucells - qp[j]
    r2 = np.maximum((d * d).sum(-1), 1e-30)
    a_uni[j] = (ucm[:, None] * d * (r2 ** -1.5)[:, None]).sum(0)

fe, te = exact_field(pos_t, mass_t, q_t, 1e-4, 32)
fe = fe.double().numpy()
te = te.double().numpy()
fe_p = fe - a_uni


def per_node(a, b):
    e = np.linalg.norm(a - b, axis=-1) / np.maximum(np.linalg.norm(b, axis=-1), 1e-30)
    return float(e.mean()), float(np.median(e))


print(f"|a_isolated|  {np.linalg.norm(fe, axis=-1).mean():8.3f}")
print(f"|a_uniform|   {np.linalg.norm(a_uni, axis=-1).mean():8.3f}")
print(f"|a_peculiar|  {np.linalg.norm(fe_p, axis=-1).mean():8.3f}")
print()

res = {"n": N, "q": Q, "box": box, "rho_bar": rho_bar,
       "uniform_field_mean": float(np.linalg.norm(a_uni, axis=-1).mean()),
       "isolated_force_mean": float(np.linalg.norm(fe, axis=-1).mean()),
       "peculiar_force_mean": float(np.linalg.norm(fe_p, axis=-1).mean()), "orders": {}}

for p, use_q in ((0, False), (1, True)):
    t0 = time.perf_counter()
    center = pos_t.mean(0).detach()
    size = float((pos_t.max(0).values - pos_t.min(0).values).max().item()) * 1.05
    tree = BarnesHutTree(pos_t, center=center, size=size, max_leaf=8, max_depth=20)
    moments = tree.moments(mass_t)
    tf, tt, _, _ = tree_field(tree, moments, pos_t, mass_t, q_t, 0.5, use_q,
                              opening_mode="com", softening=1e-4)
    tf = tf.double().numpy()
    tt = tt.double().numpy()
    iso_f, iso_fm = per_node(tf, fe)
    pec_f, pec_fm = per_node(tf, fe_p)
    iso_t, _ = per_node(tt.reshape(Q, -1), te.reshape(Q, -1))
    res["orders"][f"p{p}"] = {
        "force_vs_isolated": iso_f, "force_vs_isolated_median": iso_fm,
        "force_vs_peculiar": pec_f, "force_vs_peculiar_median": pec_fm,
        "tidal_vs_isolated": iso_t, "penalty_factor": pec_f / iso_f,
        "field_s": time.perf_counter() - t0,
    }
    print(f"p={p}: force  isolated {iso_f:.3e}  ->  peculiar {pec_f:.3e}   "
          f"(x{pec_f / iso_f:.2f} worse)   tidal {iso_t:.3e} (unchanged)")

os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
out = os.path.join(ROOT, "outputs", "isolated_convention_penalty.json")
json.dump(res, open(out, "w", encoding="utf-8"), indent=2)
print("wrote", out)
