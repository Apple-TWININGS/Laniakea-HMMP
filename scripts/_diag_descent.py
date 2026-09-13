"""Diagnose why the geometric-centre criterion terminates the descent abnormally at large theta.

Anomaly: on the Lumyn `binary_star` scene at n=600, the reported far-interaction count is
12872 at theta=0.5 but only 1025 at theta=0.6 and 0.7 -- yet raising theta can only make the
acceptance test `size/dist < theta` EASIER, so the count must be non-decreasing in theta. Either
the descent is terminating early, or interactions are being dropped.

This walks one query particle level by level under both criteria and prints the frontier sizes.
"""
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))

from laniakea_hmmp.models.barnes_hut import BarnesHutTree  # noqa: E402

repo = os.path.dirname(_HERE)
d = np.load(os.path.join(repo, "data_cache", "lumyn_binary_star.npz"))
pos = torch.from_numpy(d["pos"].astype(np.float32))
mass = torch.from_numpy(d["mass"].astype(np.float32))

center = pos.mean(0).detach().cpu()
size = float((pos.max(0).values - pos.min(0).values).max().item())
tree = BarnesHutTree(pos, center=center, size=size, max_leaf=16, max_depth=20)
moments = tree.moments(mass)
com = moments["com"]

print(f"n={tree.n}  cells={len(tree.cell_center)}  box size={size:.1f}")
print(f"root cell_size={tree.cell_size[0]:.1f}  root geo centre={tree.cell_center[0]}")
print(f"mass max share={float(mass.max()/mass.sum()):.4f}")
print(f"tree depth max={int(tree.cell_depth.max())}  n_leaves={int(tree.cell_is_leaf.sum())}")
print()

cell_center_t = torch.from_numpy(tree.cell_center).float()
cell_size_t = torch.from_numpy(tree.cell_size).float()
children_t = torch.from_numpy(tree.cell_children).long()
is_leaf_t = torch.from_numpy(tree.cell_is_leaf)

# One query particle: the one nearest a heavy particle, i.e. most exposed.
heavy = int(torch.argmax(mass))
q = heavy
print(f"tracing query particle {q}: |x|={float(pos[q].norm()):.1f} mass={float(mass[q]):.4f}")
print()

for mode in ("center", "com"):
    print(f"--- mode={mode} ---")
    for theta in (0.5, 0.7):
        src = torch.tensor([q])
        cell = torch.tensor([0])
        far = near = 0
        level = 0
        while src.numel() > 0 and level < 40:
            if mode == "com":
                diff = pos[src] - com[cell]
            else:
                diff = pos[src] - cell_center_t[cell]
            dist = diff.norm(dim=-1) + 1e-8
            opening = (cell_size_t[cell] / dist) < theta
            n_far = int(opening.sum())
            near_leaf = (~opening) & is_leaf_t[cell]
            n_near = int(near_leaf.sum())
            expand = (~opening) & (~is_leaf_t[cell])
            e_src = src[expand]
            e_cell = cell[expand]
            far += n_far
            near += n_near
            if level < 4 or e_src.numel() == 0:
                print(f"  th={theta} L{level}: frontier={src.numel():5d} far={n_far:5d} "
                      f"near_leaf={n_near:3d} expand={e_src.numel():5d} "
                      f"size={float(cell_size_t[cell[0]]):.4g} dist={float(dist[0]):.4g} "
                      f"ratio={float(cell_size_t[cell[0]]/dist[0]):.4g} open={bool(opening[0])}")
            if e_src.numel() == 0:
                break
            ch = children_t[e_cell]
            src_x = e_src.unsqueeze(1).expand(-1, 8).reshape(-1)
            cell_x = ch.reshape(-1)
            keep = cell_x >= 0
            src = src_x[keep]
            cell = cell_x[keep]
            level += 1
        print(f"  th={theta} TOTAL far={far} near_leaf={near} levels={level}")
    print()
