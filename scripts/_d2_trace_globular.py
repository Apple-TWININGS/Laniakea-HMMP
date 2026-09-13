"""D2c -- trace the globular_cluster onset: which admitted cells cause the theta=0.80 -> 0.90 jump?

`d2_scene_threshold_sweep.py` found a sharp, reproducible onset in the *published* com criterion on
Lumyn's `globular_cluster` (45.5% of the mass in one particle): force error 3.86e-3 -> 2.82e-1 and
cosine 0.99999 -> 0.884 between theta=0.80 and 0.90. A controlled mass-concentration sweep did NOT
reproduce it, so concentration alone is not the cause.

This asks the direct question: for the query nodes that degrade, what is the closest admitted cell
in units of its own size, and is it a cell that *contains* the query particle?

Run: python scripts/_d2_trace_globular.py
"""
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))

from exact_nbody_sampled import exact_field, tree_field  # noqa: E402

from laniakea_hmmp.models.barnes_hut import BarnesHutTree  # noqa: E402

REPO = os.path.dirname(_HERE)
d = np.load(os.path.join(REPO, "data_cache", "lumyn_globular_cluster.npz"))
pos_np = d["pos"].astype(np.float32)
mass_np = d["mass"].astype(np.float32)
pos = torch.from_numpy(pos_np)
mass = torch.from_numpy(mass_np)
n = pos.shape[0]

tree = BarnesHutTree(pos, max_leaf=16, max_depth=20)
moments = tree.moments(mass)
com = moments["com"]

heavy = int(torch.argmax(mass))
print(f"n={n} cells={len(tree.cell_center)} heavy particle={heavy} "
      f"mass share={float(mass[heavy]/mass.sum()):.4f} at |x|={float(pos[heavy].norm()):.4g}")
print(f"root size={tree.size:.4g}")
print()

rng = np.random.default_rng(int(os.environ.get("TRACE_SEED", "2")))
Q = 256
qsel = torch.from_numpy(np.sort(rng.choice(n, size=Q, replace=False)))
fe, te = exact_field(pos, mass, qsel, 1e-4, 256)
print(f"query seed = {os.environ.get('TRACE_SEED', '2')}")
print()

results = {}
for th in (0.70, 0.80, 0.85, 0.90, 1.00):
    fa, ta, nf, nn = tree_field(tree, moments, pos, mass, qsel, th, False, opening_mode="com")
    per_node = (fa - fe).norm(dim=-1) / fe.norm(dim=-1).clamp_min(1e-30)
    cos = float(torch.nn.functional.cosine_similarity(fa.flatten(), fe.flatten(), dim=0))
    results[th] = (per_node.detach(), cos)
    pn = per_node.detach().numpy()
    order = np.argsort(-pn)
    top1 = pn[order[0]] / max(pn.sum(), 1e-30)
    top5 = pn[order[:5]].sum() / max(pn.sum(), 1e-30)
    print(f"th={th:.2f}  cos={cos:.5f}  median={np.median(pn):.3e}  max={pn.max():.3e}  "
          f"top1 share={100*top1:.1f}%  top5 share={100*top5:.1f}%  far={int(nf)}")

print()
print("=== for the worst query nodes at theta=0.90, inspect their admitted far cells ===")
th = 0.90
fs, fc, ns, nc = tree.build_interaction_list(theta=th, device=torch.device("cpu"),
                                             query_nodes=qsel, opening_mode="com",
                                             com=moments["com"])
fs_np, fc_np = fs.numpy(), fc.numpy()
cell_size = tree.cell_size[fc_np]
cell_com = com[fc_np].numpy()
# NOTE: with query_nodes=, the returned src/far_src are *global node indices*, not local 0..Q-1.
qpos = pos_np[fs_np]
dist = np.linalg.norm(cell_com - qpos, axis=1)
ratio = cell_size / np.maximum(dist, 1e-30)
# Is the admitted cell one that actually contains the query particle?
contains = np.abs(qpos - tree.cell_center[fc_np]).max(axis=1) <= cell_size / 2.0

pn = results[th][0].numpy()
glob = qsel.numpy()  # local index -> global particle index
worst_local = [int(i) for i in np.argsort(-pn)[:3]]
print(f"  worst query nodes (global index): {[int(glob[i]) for i in worst_local]}")
for wl in worst_local:
    g = int(glob[wl])
    m = fs_np == g
    if not m.any():
        print(f"   node {g}: no far cells admitted")
        continue
    r = ratio[m]
    dmin = dist[m].min()
    j = int(np.argmin(dist[m]))
    print(f"   node {g}: per-node rel err={pn[wl]:.3e}  far={int(m.sum())}  "
          f"min|com-x|={dmin:.4g}  size there={cell_size[m][j]:.4g}  "
          f"ratio there={r[j]:.4f}  contains query? {bool(contains[m][j])}  min ratio={r.min():.4f}")
print()
print("  For reference, a correct com test should refuse any cell that contains the query particle,")
print("  because 'size/dist < theta' with dist -> 0 cannot hold. Any True above is the smoking gun.")
