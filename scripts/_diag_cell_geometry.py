"""Check the octree's recorded cell geometry against its own particle contents.

Suspicion: in ``BarnesHutTree._build_tree`` the child centre is placed at
``parent_centre +/- sz/2`` while the child's size is ``sz/2``. The centre of an octant of a
cell of side ``sz`` is at ``parent_centre +/- sz/4``, so the recorded centres look displaced by
a factor of two, which would put them outside the boxes whose particles they describe.

If true this matters a lot: the multipole is expanded about ``moments['com']`` (computed from the
particles, hence unaffected), but BOTH the ``"center"`` and ``"surface"`` opening tests measure
distance to ``cell_center``. A wrong ``cell_center`` therefore corrupts both.

Check: for every cell, all of its member particles must lie inside [centre - size/2, centre +
size/2]. This is the defining property of an octree cell and is independent of any approximation.
"""
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))

from laniakea_hmmp.models.barnes_hut import BarnesHutTree  # noqa: E402


def check(tag, pos_np):
    pos = torch.from_numpy(pos_np.astype(np.float32))
    mass = torch.ones(pos.shape[0], dtype=torch.float32)
    center = pos.mean(0).detach().cpu()
    size = float((pos.max(0).values - pos.min(0).values).max().item())
    tree = BarnesHutTree(pos, max_leaf=16, max_depth=20)

    # Recover each cell's particle membership by walking leaves.
    n_cells = len(tree.cell_center)
    member = [[] for _ in range(n_cells)]
    for node in range(n_cells):
        if tree.cell_is_leaf[node]:
            for pid in tree.leaf_particles_of(node):
                member[node].append(int(pid))
    # propagate up
    for d in range(int(tree.cell_depth.max()), 0, -1):
        for node in np.nonzero(tree.cell_depth == d)[0]:
            p = tree.cell_parent[node]
            if p >= 0:
                member[p].extend(member[node])

    half = tree.cell_size / 2.0
    bad = 0
    checked = 0
    worst = 0.0
    per_depth = {}
    for node in range(n_cells):
        if not member[node]:
            continue
        checked += 1
        pts = pos_np[np.array(member[node])]
        # Chebyshev distance from the recorded centre, in units of the half-side.
        excess = np.abs(pts - tree.cell_center[node]).max() / max(half[node], 1e-30)
        below = float(excess.max())
        if below > 1.0 + 1e-3:
            bad += 1
        worst = max(worst, below)
        d = int(tree.cell_depth[node])
        per_depth[d] = max(per_depth.get(d, 0.0), below)

    print(f"--- {tag}: n={pos.shape[0]} cells={n_cells} box={size:.4g}")
    print(f"    cells with particles: {checked}")
    print(f"    cells whose particles fall OUTSIDE [centre +/- size/2]: {bad} "
          f"({100.0*bad/max(checked,1):.1f}%)")
    print(f"    worst particle distance from recorded centre, in half-sides: {worst:.3f}")
    print(f"    (1.0 = exactly on the box face; 2.0 = the centre is a full side off)")
    print(f"    worst by depth: " + ", ".join(f"d{k}:{v:.2f}" for k, v in sorted(per_depth.items())[:8]))
    print()
    return bad, checked, worst


rng = np.random.default_rng(0)

print("=" * 78)
print("Is BarnesHutTree.cell_center the geometric centre of the cell it claims to describe?")
print("=" * 78)
print()
check("uniform random in [0,1)^3", rng.random((2000, 3)) * 100.0)

d = np.load(os.path.join(os.path.dirname(_HERE), "data_cache", "lumyn_binary_star.npz"))
check("lumyn binary_star", d["pos"])

d = np.load(os.path.join(os.path.dirname(_HERE), "data_cache", "synthetic_n200000.npz"))
check("lognormal cloud (20k subsample)", d["pos"][:20000])
