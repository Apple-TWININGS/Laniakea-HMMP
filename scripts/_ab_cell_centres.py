"""A/B: does the theta=0.70 blow-up come from the criterion, or from the octree's cell centres?

``BarnesHutTree._build_tree`` historically offsets a child centre by ``sz/2`` where an octant
centre is at ``sz/4``, so the recorded ``cell_center`` sits a full cell-side away from the box the
cell occupies (``scripts/_diag_cell_geometry.py``: ~99% of cells violate
``particles in [centre +/- size/2]``, worst case exactly 2.0 half-sides). The ``"center"`` and
``"surface"`` opening tests both measure distance to that point; ``moments["com"]`` is computed
from the particles and is unaffected.

This script builds the same tree twice -- historical offset vs corrected ``sz/4`` offset -- and
measures, for each, the operator's force and tidal error against the exact reference over a theta
grid and for all three acceptance criteria. It answers:

  * Does the corrected geometry repair the ``"center"`` criterion's blow-up?
  * Does the classical ``"com"`` criterion behave the same under both geometries (it should, since
    it never reads ``cell_center``)?

Run:  python scripts/_ab_cell_centres.py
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
NPZ = os.path.join(REPO, "data_cache", "lumyn_binary_star.npz")
N, Q, THETAS = 600, 256, (0.3, 0.5, 0.6, 0.7)


def geometry_report(tree, pos_np, tag):
    n_cells = len(tree.cell_center)
    member = [[] for _ in range(n_cells)]
    for node in range(n_cells):
        if tree.cell_is_leaf[node]:
            for pid in tree.leaf_particles_of(node):
                member[node].append(int(pid))
    for d in range(int(tree.cell_depth.max()), 0, -1):
        for node in np.nonzero(tree.cell_depth == d)[0]:
            p = tree.cell_parent[node]
            if p >= 0:
                member[p].extend(member[node])
    half = tree.cell_size / 2.0
    bad = checked = 0
    worst = 0.0
    for node in range(n_cells):
        if not member[node]:
            continue
        checked += 1
        pts = pos_np[np.array(member[node])]
        e = float((np.abs(pts - tree.cell_center[node]).max(axis=1) / max(half[node], 1e-30)).max())
        worst = max(worst, e)
        if e > 1.0 + 1e-3:
            bad += 1
    print(f"  [{tag}] cells with particles={checked}  outside their own box={bad} "
          f"({100.0*bad/max(checked,1):.1f}%)  worst offset={worst:.3f} half-sides")
    return worst


def main() -> int:
    d = np.load(NPZ)
    pos_np = d["pos"].astype(np.float32)
    mass_np = d["mass"].astype(np.float32)
    pos = torch.from_numpy(pos_np)
    mass = torch.from_numpy(mass_np)
    center = pos.mean(0).detach()
    size = float((pos.max(0).values - pos.min(0).values).max().item())
    rng = np.random.default_rng(0)
    qsel = torch.from_numpy(np.sort(rng.choice(pos.shape[0], size=Q, replace=False)))

    out = {}
    for tag, corrected in (("legacy sz/2 offset", False), ("corrected sz/4 offset", True)):
        print("=" * 84)
        print(f"{tag}   (correct_cell_centres={corrected})")
        print("=" * 84)
        if corrected:
            tree = BarnesHutTree(pos, max_leaf=16, max_depth=20)
        else:
            tree = BarnesHutTree(pos, center=center, size=size, max_leaf=16, max_depth=20,
                                 legacy_geometry=True)
        geometry_report(tree, pos_np, tag)
        moments = tree.moments(mass)
        fe, te = exact_field(pos, mass, qsel, 1e-4, 256)
        print(f"  {'criterion':>9} {'theta':>6} {'force rel':>12} {'cos':>10} {'tidal rel':>12} "
              f"{'far':>8} {'near':>7}")
        for mode in ("center", "com", "surface"):
            for th in THETAS:
                fa, ta, nf, nn = tree_field(tree, moments, pos, mass, qsel, th, False,
                                            opening_mode=mode)
                fr = float((fa - fe).norm() / fe.norm())
                tr = float((ta - te).flatten(1).norm(dim=-1).div(
                    te.flatten(1).norm(dim=-1).clamp_min(1e-30)).mean())
                cos = float(torch.nn.functional.cosine_similarity(
                    fa.flatten(), fe.flatten(), dim=0))
                out[(tag, mode, th)] = (fr, cos, tr)
                flag = "  <-- BLOW-UP" if tr > 1.0 or cos < 0.9 else ""
                print(f"  {mode:>9} {th:>6} {fr:>12.4e} {cos:>10.5f} {tr:>12.4e} "
                      f"{nf:>8} {nn:>7}{flag}")
        print()

    print("=" * 84)
    print("VERDICT")
    print("=" * 84)
    for mode in ("center", "com", "surface"):
        a = out[("legacy sz/2 offset", mode, 0.7)][2]
        b = out[("corrected sz/4 offset", mode, 0.7)][2]
        ca = out[("legacy sz/2 offset", mode, 0.7)][1]
        cb = out[("corrected sz/4 offset", mode, 0.7)][1]
        print(f"  theta=0.70, {mode:>8}: tidal {a:.3e} -> {b:.3e} | cos {ca:.5f} -> {cb:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
