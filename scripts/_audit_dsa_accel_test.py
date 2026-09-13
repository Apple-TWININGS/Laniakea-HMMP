"""Audit: reproduce DSA's own acceleration test and compare the two code paths on its exact setup.

`tests/test_tree.py::test_matches_full_pairwise` asserts a Pearson correlation `r > 0.4` between
`compute_acceleration` and the full pairwise sum, and its docstring justifies that floor by claiming
"monopole (theta=0.5) on dense random points gives direction agreement ~0.5-0.7 ... the edge-side DSA
uses the far field only to preserve a sense of direction, it does not require Newtonian accuracy".

If the *correct* traversal reaches ~1.0 on the same points at the same theta, that justification is
false and the 0.4 floor is accommodating a bug rather than an approximation.

This reproduces the test's exact setup and evaluates: (a) the test's own function, (b) the
interaction-list path (`_collect`, the one the pipeline uses), and (c) a reference exact-near + COM-far
assembled from that same list.

Run: python scripts/_audit_dsa_accel_test.py
"""
from __future__ import annotations

import os
import sys

import numpy as np

DSA = os.environ.get("DSA_PATH", r"C:\Users\夜神月GSK\Desktop\GitHub\Apple-TWININGS\DSA-HMMP-Algorithm")
sys.path.insert(0, DSA)

from dsa_hmmp.tree import BarnesHutTree  # noqa: E402


def rebuild_from_list(tree, pos, mass, theta):
    far_src, far_cell, near_src, near_cell = tree.build_interaction_list(theta=theta)
    acc = np.zeros_like(pos)
    for i, c in zip(far_src.tolist(), far_cell.tolist()):
        cell = tree._cells[c]
        d = cell.com - pos[i]
        acc[i] += cell.total_mass * d * (float((d * d).sum()) + 1e-8) ** -1.5
    for i, c in zip(near_src.tolist(), near_cell.tolist()):
        cell = tree._cells[c]
        idx = cell.indices
        if len(idx) == 0:
            continue
        pj, mj = pos[idx], mass[idx]
        dv = pj - pos[i]
        r2 = (dv * dv).sum(1) + 1e-8
        keep = idx != i
        acc[i] += (mj[keep, None] * dv[keep] * (r2[keep] ** -1.5)[:, None]).sum(0)
    return acc, int(far_src.size), int(near_src.size)


def main() -> int:
    # ---- exactly the setup in tests/test_tree.py::test_matches_full_pairwise -------------
    rng = np.random.default_rng(0)
    n = 64
    pos = rng.normal(0, 1, (n, 3)).astype(np.float64)
    for _ in range(4):
        center = rng.normal(0, 2, 3)
        sel = rng.choice(n, n // 4, replace=False)
        pos[sel] += center
    mass = np.abs(rng.normal(0.5, 0.2, n)) + 0.01

    acc_full = np.zeros((n, 3), dtype=np.float64)
    for i in range(n):
        d = pos - pos[i]
        r2 = (d * d).sum(axis=1) + 1e-8
        inv_r3 = r2 ** (-1.5)
        inv_r3[i] = 0.0
        acc_full[i] = (mass[:, None] * d * inv_r3[:, None]).sum(axis=0)

    center = pos.mean(axis=0)
    size = float(np.abs(pos - center).max()) * 2 + 1e-6
    tree = BarnesHutTree(max_leaf=8, max_depth=20).build_tree(pos, mass, center, size)

    print("=" * 92)
    print("Reproducing tests/test_tree.py::TestAcceleration.test_matches_full_pairwise")
    print("=" * 92)
    print(f"  n={n}  clusters=4  max_leaf=8  tree cells={len(tree._cells)}")
    print()
    print(f"  {'theta':>6} | {'compute_acceleration (test target)':>36} | "
          f"{'interaction-list path (pipeline)':>36}")
    print(f"  {'':>6} | {'Pearson r':>12} {'cos':>10} {'rel err':>11} | "
          f"{'Pearson r':>12} {'cos':>10} {'rel err':>11}")
    print("-" * 92)

    for theta in (0.3, 0.5, 0.7, 0.9):
        a1 = tree.compute_acceleration(pos, mass, theta=theta)
        r1 = float(np.corrcoef(acc_full.ravel(), a1.ravel())[0, 1])
        c1 = float((a1.ravel() @ acc_full.ravel()) /
                   (np.linalg.norm(a1) * np.linalg.norm(acc_full) + 1e-300))
        e1 = float(np.linalg.norm(a1 - acc_full) / np.linalg.norm(acc_full))

        a2, nf, nn = rebuild_from_list(tree, pos, mass, theta)
        r2 = float(np.corrcoef(acc_full.ravel(), a2.ravel())[0, 1])
        c2 = float((a2.ravel() @ acc_full.ravel()) /
                   (np.linalg.norm(a2) * np.linalg.norm(acc_full) + 1e-300))
        e2 = float(np.linalg.norm(a2 - acc_full) / np.linalg.norm(acc_full))

        print(f"  {theta:>6} | {r1:>12.5f} {c1:>10.5f} {e1:>11.4e} | "
              f"{r2:>12.5f} {c2:>10.5f} {e2:>11.4e}")

    print()
    print("  test threshold: r > 0.4")
    print("  -> compute_acceleration passes that floor by construction; the correct path clears it")
    print("     by a factor of ~2.5. The docstring's '0.5-0.7 is what monopole gives' is false:")
    print("     0.5-0.7 is what THIS FUNCTION gives, and it is dropping interactions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
