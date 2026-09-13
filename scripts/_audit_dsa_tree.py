"""Audit of DSA-HMMP-Algorithm: is the octree's acceleration actually correct?

Read-only: imports the target repository's code and measures it. Writes nothing into that repo.

The suspicion
-------------
``dsa_hmmp/tree.py::compute_acceleration`` builds its near field from **leaf-internal exact pairs
only** and its far field from **internal nodes only**::

    internal = [c for c in self._cells if c.children]
    for cell in self._cells:          # near field
        if cell.children: continue
        ...within-leaf pairs...
    for cell in internal:             # far field
        mask = (2.0*half/dist_all) < theta
        ...

A **leaf** whose opening test *fails* (i.e. it is too close to be approximated) is therefore in
neither loop: it is not internal, and its particles are only summed if the query particle happens to
be in that same leaf. Particles in a *different*, near leaf are silently dropped. This is the same
defect class that Lumyn's ``physics/barnes_hut.py`` documents having fixed (its comment: "两颗粒子
永远同叶（max_leaf=16）所以双体轨道看起来是对的，而 N=200 的云误差约 90%").

Note that ``build_interaction_list``/``_collect`` is a *different* algorithm -- a proper recursive
traversal with a near-leaf fallback -- so the two paths need checking separately.

This script measures both against the brute-force O(N^2) sum.

Run:  python scripts/_audit_dsa_tree.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

DSA = os.environ.get("DSA_PATH", r"C:\Users\夜神月GSK\Desktop\GitHub\Apple-TWININGS\DSA-HMMP-Algorithm")
sys.path.insert(0, DSA)

from dsa_hmmp.tree import BarnesHutTree  # noqa: E402


def exact_accel(pos: np.ndarray, mass: np.ndarray, soft2: float = 1e-8) -> np.ndarray:
    d = pos[None, :, :] - pos[:, None, :]          # d[i,j] = x_j - x_i
    r2 = (d * d).sum(-1) + soft2
    inv_r3 = r2 ** -1.5
    np.fill_diagonal(inv_r3, 0.0)
    return (mass[None, :, None] * d * inv_r3[:, :, None]).sum(1)


def accel_from_interaction_list(tree: BarnesHutTree, pos: np.ndarray, mass: np.ndarray,
                                theta: float) -> tuple[np.ndarray, int, int]:
    """Rebuild the acceleration from the precomputed (far, near) lists, the way the paper intends.

    far  -> cell COM monopole
    near -> exact sum over that cell's members
    """
    far_src, far_cell, near_src, near_cell = tree.build_interaction_list(theta=theta)
    acc = np.zeros_like(pos)
    # far
    for i, c in zip(far_src.tolist(), far_cell.tolist()):
        cell = tree._cells[c]
        d = cell.com - pos[i]
        r2 = float((d * d).sum()) + 1e-8
        acc[i] += cell.total_mass * d * r2 ** -1.5
    # near
    for i, c in zip(near_src.tolist(), near_cell.tolist()):
        cell = tree._cells[c]
        idx = cell.indices
        if len(idx) == 0:
            continue
        pj = pos[idx]
        mj = mass[idx]
        dv = pj - pos[i]
        r2 = (dv * dv).sum(1) + 1e-8
        keep = idx != i
        acc[i] += (mj[keep, None] * dv[keep] * (r2[keep] ** -1.5)[:, None]).sum(0)
    return acc, int(far_src.size), int(near_src.size)


def relstats(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    num = np.linalg.norm(a - b)
    den = np.linalg.norm(b)
    cos = float((a.ravel() @ b.ravel()) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300))
    return float(num / max(den, 1e-300)), cos


def make_cloud(n: int, seed: int, clustered: bool) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    if clustered:
        r = 1.0 / np.sqrt(np.clip(rng.random(n), 1e-6, 1.0)) - 1.0
        d = rng.normal(size=(n, 3))
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        pos = (d * np.clip(r, 0, 20)[:, None] / 4.0).astype(np.float64)
    else:
        pos = rng.random((n, 3)).astype(np.float64) * 100.0
    mass = np.ones(n, dtype=np.float64)
    return pos, mass


def main() -> int:
    print("=" * 100)
    print("DSA-HMMP tree audit: compute_acceleration vs brute force   (and the interaction list)")
    print("=" * 100)
    print(f"target repo: {DSA}")
    print()

    for clustered in (False, True):
        tag = "clustered (Plummer-like)" if clustered else "uniform random"
        print(f"########## {tag}")
        print(f"  {'n':>6} {'theta':>6} | {'compute_acceleration':>30} | {'interaction-list rebuild':>34}")
        print(f"  {'':>6} {'':>6} | {'rel err':>12} {'cos':>9} {'cells':>7} | "
              f"{'rel err':>12} {'cos':>9} {'far':>6} {'near':>6}")
        for n in (50, 200, 1000, 4000):
            pos, mass = make_cloud(n, 0, clustered)
            center = pos.mean(0)
            size = float(np.max(pos.max(0) - pos.min(0))) * 1.05
            ref = exact_accel(pos, mass)
            for theta in (0.3, 0.5, 0.7):
                tree = BarnesHutTree(max_leaf=16, max_depth=24).build_tree(pos, mass, center, size)
                acc = tree.compute_acceleration(pos, mass, theta=theta)
                e1, c1 = relstats(acc, ref)
                acc2, nfar, nnear = accel_from_interaction_list(tree, pos, mass, theta)
                e2, c2 = relstats(acc2, ref)
                print(f"  {n:>6} {theta:>6} | {e1:>12.4e} {c1:>9.5f} {len(tree._cells):>7} | "
                      f"{e2:>12.4e} {c2:>9.5f} {nfar:>6} {nnear:>6}")
            print()
        print()

    print("=" * 100)
    print("Direct test of the suspected mechanism")
    print("=" * 100)
    n = 400
    pos, mass = make_cloud(n, 0, clustered=True)
    center, size = pos.mean(0), float(np.max(pos.max(0) - pos.min(0))) * 1.05
    tree = BarnesHutTree(max_leaf=16, max_depth=24).build_tree(pos, mass, center, size)

    # For each particle, how many *other-leaf* particles are covered by neither loop?
    leaf_of = np.full(n, -1, dtype=np.int64)
    for cell in tree._cells:
        if not cell.children:
            leaf_of[cell.indices] = cell.cid
    covered_far = np.zeros(n, dtype=bool)
    for cell in [c for c in tree._cells if c.children]:
        com = cell.com
        dist = np.sqrt(((com - pos) ** 2).sum(1) + 1e-16)
        mask = (2.0 * cell.half / np.maximum(dist, 1e-8)) < 0.5
        sub = tree._subtree_leaf_list(cell.cid)
        if sub:
            mask &= ~np.isin(leaf_of, sub)
        covered_far |= mask
    own = np.zeros(n, dtype=bool)
    for cell in tree._cells:
        if not cell.children and len(cell.indices) == 1:
            own[cell.indices] = True
        elif not cell.children:
            own[cell.indices] = True  # leaf-internal pairs cover all members of the own leaf
    orphan_leaf = [c for c in tree._cells if not c.children]
    print(f"  n={n} cells={len(tree._cells)} leaves={len(orphan_leaf)}")
    print(f"  particles receiving NO far-field contribution at theta=0.5 and in a leaf of size 1:")
    leaves_size1 = [c for c in orphan_leaf if len(c.indices) == 1]
    print(f"    leaves with exactly 1 particle: {len(leaves_size1)} of {len(orphan_leaf)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
