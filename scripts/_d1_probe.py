"""Probe: why does d1_hmmp_inversion.amplification_factor return nan / cosine 0?"""
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))

from exact_nbody_sampled import exact_field, tree_field  # noqa: E402

from laniakea_hmmp.models.barnes_hut import BarnesHutTree  # noqa: E402

rng = np.random.default_rng(0)
n, seed = 200, 0
r = 1.0 / np.sqrt(np.clip(rng.random(n), 1e-6, 1.0)) - 1.0
r = np.clip(r, 0.0, 20.0) / 4.0
d = rng.normal(size=(n, 3))
d /= np.linalg.norm(d, axis=1, keepdims=True)
pos_np = (d * r[:, None]).astype(np.float32)
mass_np = np.ones(n, dtype=np.float32)
pos_np -= (mass_np[:, None] * pos_np).sum(0) / mass_np.sum()

pos = torch.from_numpy(pos_np)
mass = torch.from_numpy(mass_np)
qsel = torch.from_numpy(np.sort(rng.choice(n, size=128, replace=False)))

tree = BarnesHutTree(pos, max_leaf=16, max_depth=20)
moments = tree.moments(mass)

fe, te = exact_field(pos, mass, qsel, 1e-4, 256)
print("exact force norm :", float(fe.norm()), " shape", tuple(fe.shape))
print("exact tidal norm :", float(te.norm()), " shape", tuple(te.shape))
print("te.requires_grad :", te.requires_grad)

w = (te * te).sum(dim=(-2, -1))
print("w  : min", float(w.min()), "max", float(w.max()), "mean", float(w.mean()))
w = w / w.mean().clamp_min(1e-30)
print("w normalised: min", float(w.min()), "max", float(w.max()), "requires_grad", w.requires_grad)

# operator tidal vs exact
with torch.no_grad():
    _f2, t2, _a, _b = tree_field(tree, moments, pos, mass, qsel, 0.5, False, opening_mode="com")
per = ((t2 - te).flatten(1).norm(dim=-1) / te.flatten(1).norm(dim=-1).clamp_min(1e-30))
print("per-node tidal rel err: mean", float(per.mean()), "median", float(per.median()),
      "max", float(per.max()))

# grad through the exact field
pe = pos.detach().clone().requires_grad_(True)
fe2, te2 = exact_field(pe, mass, qsel, 1e-4, 256)
print("te2.requires_grad:", te2.requires_grad, " te2 grad_fn:", type(te2.grad_fn).__name__)
L = (w * (te2 * te2).sum(dim=(-2, -1))).sum()
print("loss (exact, at pe):", float(L))
g_ex, = torch.autograd.grad(L, pe)
print("g_ex norm:", float(g_ex.norm()), " finite:", bool(torch.isfinite(g_ex).all()), " max", float(g_ex.abs().max()))

# grad through the operator
p = pos.detach().clone().requires_grad_(True)
_f3, t3, _a, _b = tree_field(tree, moments, p, mass, qsel, 0.5, False, opening_mode="com")
print("t3.requires_grad:", t3.requires_grad, " grad_fn:", type(t3.grad_fn).__name__)
L2 = (w * (t3 * t3).sum(dim=(-2, -1))).sum()
print("loss (operator):", float(L2))
g_op, = torch.autograd.grad(L2, p)
print("g_op norm:", float(g_op.norm()), " finite:", bool(torch.isfinite(g_op).all()), " max", float(g_op.abs().max()))
