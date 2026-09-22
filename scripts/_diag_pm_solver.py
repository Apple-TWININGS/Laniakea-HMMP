# -*- coding: utf-8 -*-
"""Decompose PM's error: my solver, or the method's own smoothing?

PM's per-node force error against brute force is 98.2% at mesh 64^3, 128^3 AND 256^3. A resolution
limit would move when the mesh is refined 16x; this does not move at all, so the residual is
systematic. Two candidates: (a) my FFT solve / gradient / interpolation is wrong, or (b) PM's field
really is the field of the CIC-deposited density, which is not the field of the particles.

This separates them by comparing PM against a DIRECT SUM over the same deposited grid -- every cell a
point mass at its centre. That reference shares the deposition with PM and shares nothing else.

Run:  python scripts/_diag_pm_solver.py [--mesh 64 128] [--n-query 256]
"""
import argparse
import os
import sys
import time

import numpy as np

ROOT = r"D:\my_projects\Laniakea-HMMP"
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, os.path.join(ROOT, "src"))

from eval_pm_baseline import cic_deposit, cic_read, pm_solve   # noqa: E402


def direct_cell_sum(cells, cmass, qpos, qchunk=64, cchunk=4096):
    """Sum over grid cells treated as point masses, chunked over BOTH sides.

    Chunking only the queries is what made the first version of this hang: (128, 2.1e6, 3) float64 is
    6.4 GB. Nested chunking keeps the transient at ~10 MB and the loop is still O(Q * cells).
    """
    out = np.zeros((qpos.shape[0], 3))
    for a in range(0, qpos.shape[0], qchunk):
        q = qpos[a:a + qchunk]
        acc = np.zeros((q.shape[0], 3))
        for c in range(0, cells.shape[0], cchunk):
            d = cells[c:c + cchunk][None, :, :] - q[:, None, :]
            r2 = np.maximum((d * d).sum(-1), 1e-30)
            acc += (cmass[c:c + cchunk][None, :, None] * d
                    * (r2 ** -1.5)[..., None]).sum(1)
        out[a:a + qchunk] = acc
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", type=int, nargs="+", default=[64, 128])
    ap.add_argument("--n", type=int, default=2_300_000)
    ap.add_argument("--n-query", type=int, default=256)
    args = ap.parse_args()

    npz = np.load(os.path.join(ROOT, "data_cache", "camels_2M3.npz"), allow_pickle=True)
    box = float(npz["box_len"])
    rng = np.random.default_rng(0)
    n = min(args.n, npz["pos"].shape[0])
    sel = np.sort(rng.choice(npz["pos"].shape[0], size=n, replace=False))
    pos = npz["pos"][sel].astype(np.float64)
    mass = npz["mass"][sel].astype(np.float64)
    qsel = np.sort(rng.choice(n, size=args.n_query, replace=False))
    qpos = pos[qsel]
    print(f"n={n:,} Q={qsel.size} box={box:g}")

    def rel(a, b):
        return float(np.linalg.norm(a - b, axis=-1).mean()
                     / np.linalg.norm(b, axis=-1).mean())

    # particle-level exact force at the same nodes, for scale
    acc_p = direct_cell_sum(pos, mass, qpos, qchunk=64, cchunk=8192)

    for m in args.mesh:
        dx = box / m
        g = cic_deposit(pos, mass, m, box)
        fg, _, _ = pm_solve(pos, mass, m, box, 1e-4)
        f_pm = cic_read(fg, qpos, box)

        idx = np.stack(np.meshgrid(*[np.arange(m)] * 3, indexing="ij"), -1).reshape(-1, 3)
        cells = (idx + 0.5) * dx
        cm = g.reshape(-1)
        keep = cm > 0
        cells, cm = cells[keep], cm[keep]
        t0 = time.perf_counter()
        acc_g = direct_cell_sum(cells, cm, qpos)
        t_dir = time.perf_counter() - t0

        print(f"\nM={m}  dx={dx:.4f}  cells with mass {keep.sum()}/{m ** 3}")
        print(f"   |f_pm| / |f_grid|                       = "
              f"{np.linalg.norm(f_pm, axis=-1).mean() / np.linalg.norm(acc_g, axis=-1).mean():.4f}")
        print(f"   |f_pm - f_grid| / |f_grid|              = {rel(f_pm, acc_g):.4f}"
              f"   <- if small, the SOLVER is right")
        print(f"   |f_grid| / |f_particles|                = "
              f"{np.linalg.norm(acc_g, axis=-1).mean() / np.linalg.norm(acc_p, axis=-1).mean():.4f}")
        print(f"   |f_grid - f_particles| / |f_particles|  = {rel(acc_g, acc_p):.4f}"
              f"   <- what the DEPOSITION costs")
        print(f"   |f_pm - f_particles| / |f_particles|    = {rel(f_pm, acc_p):.4f}"
              f"   <- what the paper's comparison reports")
        print(f"   direct grid sum: {t_dir:.1f}s for {keep.sum():,} cells x {qsel.size} queries")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
