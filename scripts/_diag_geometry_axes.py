"""How many independent geometry defects does the octree have?

The first regression test surfaced two failures beyond D8a (child centre offset sz/2 vs sz/4):

  * the ROOT cell is centred on the positional MEAN while its side is the max span, so particles can
    fall outside the root box; and
  * with that root, even corrected octant offsets leave particles outside their cell.

This separates the two axes: root placement (mean vs bounding-box centre) x child offset
(sz/2 legacy vs sz/4 corrected), and reports the containment violation for each of the four.
"""
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))

from laniakea_hmmp.models.barnes_hut import BarnesHutTree  # noqa: E402


def membership(tree):
    n = len(tree.cell_center)
    m = [[] for _ in range(n)]
    for node in range(n):
        if tree.cell_is_leaf[node]:
            m[node] = [int(p) for p in tree.leaf_particles_of(node)]
    for d in range(int(tree.cell_depth.max()), 0, -1):
        for node in np.nonzero(tree.cell_depth == d)[0]:
            p = tree.cell_parent[node]
            if p >= 0:
                m[p].extend(m[node])
    return m


def report(pos, center, size, corrected, tag):
    if corrected:
        tree = BarnesHutTree(pos, max_leaf=8, max_depth=20)
    else:
        tree = BarnesHutTree(pos, center=center, size=size, max_leaf=8, max_depth=20,
                             legacy_geometry=True)
    m = membership(tree)
    half = tree.cell_size / 2.0
    worst = 0.0
    bad = checked = 0
    for node in range(len(tree.cell_center)):
        if not m[node]:
            continue
        checked += 1
        pts = tree.pos[np.asarray(m[node])]
        e = float(np.abs(pts - tree.cell_center[node]).max(axis=1).max() / max(half[node], 1e-30))
        worst = max(worst, e)
        if e > 1.0 + 1e-3:
            bad += 1
    # Root containment is a separate question: is every particle in the root box at all?
    root_excess = float(np.abs(tree.pos - tree.cell_center[0]).max() / half[0])
    print(f"  {tag:<34} cells={checked:5d}  violating={bad:5d} ({100.0*bad/max(checked,1):5.1f}%)  "
          f"worst={worst:6.3f}  root_excess={root_excess:6.3f}")
    return worst, bad


rng = np.random.default_rng(0)
sets = {
    "uniform random n=1500": rng.random((1500, 3)).astype(np.float32) * 100.0,
    "gaussian n=1500": rng.normal(0, 20, (1500, 3)).astype(np.float32),
}
d = np.load(os.path.join(os.path.dirname(_HERE), "data_cache", "lumyn_binary_star.npz"))
sets["lumyn binary_star n=600"] = d["pos"].astype(np.float32)

for name, pos_np in sets.items():
    pos = torch.from_numpy(pos_np)
    span = float((pos.max(0).values - pos.min(0).values).max().item())
    mean_c = pos.mean(0).detach()
    bbox_c = ((pos.max(0).values + pos.min(0).values) / 2.0).detach()
    print(f"=== {name}   span={span:.4g}")
    print(f"    |mean - bbox_centre| = {float((mean_c - bbox_c).norm()):.4g}  "
          f"(= {float((mean_c - bbox_c).norm())/span*100:.2f}% of the span)")
    report(pos, mean_c, span, False, "mean root + legacy sz/2 offset")
    report(pos, mean_c, span, True, "mean root + corrected sz/4 offset")
    report(pos, bbox_c, span, False, "bbox root + legacy sz/2 offset")
    report(pos, bbox_c, span, True, "bbox root + corrected sz/4 offset")
    print()
