"""How informative is each candidate node feature about the density target?

The withdrawn section's "leak-free" control and the later leak-free rerun did **not** use the same
features, so their MSEs are not comparable. Both candidate sets are measured here on the same
random split, alongside the leave-one-out cell mean:

  F  linear on [|v|, v_z]                   - the *published* 100k leak-free control setting
  D  linear on [|v|, local_velocity_dispersion] - the later leak-free A/B setting
  C  leave-one-out mean target in the same 256^3 cell - no features at all

Measured on the 2.3M CAMELS contract npz:

  N          floor     F [|v|,v_z]      D [|v|,disp]   C cell-LOO   corr(disp,y)  cell occupancy
  100,000    0.032169  0.028702 (10.5%) 0.015793 (51.1%) 0.029841    +0.701        1.04
  1,000,000  0.032290  0.028876 (10.5%) 0.019417 (39.8%) 0.023532    +0.608        1.36
  2,300,000  0.032223  0.028838 (10.6%) 0.020377 (36.7%) 0.019782    +0.578        1.82

Two conclusions:
  1. The feature change alone is worth a factor 1.8 in MSE at *fixed* N (F -> D at 100k), so the
     leak-free A/B, which changed features *and* N together, cannot attribute its result to N.
  2. The linear feature bound D is *best at the smallest N*, while the cell mean C improves with N
     as occupancy rises. Both trends are sampling effects; neither measures an operator.

Usage:
    python scripts/density_feature_probe.py --npz /root/autodl-tmp/camels_2M3.npz
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from scipy.spatial import cKDTree


def knn_dispersion(pos: np.ndarray, vel: np.ndarray, k: int = 8, chunk: int = 200_000):
    """Mirror of laniakea_hmmp.data.graph.local_velocity_dispersion: dispersion over the k nearest
    neighbours *including self* (k+1 points), plus the k-th neighbour radius."""
    tree = cKDTree(pos)
    n = pos.shape[0]
    disp = np.empty(n, dtype=np.float64)
    rad = np.empty(n, dtype=np.float64)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        dist, idx = tree.query(pos[s:e], k=k + 1, workers=-1)
        rad[s:e] = dist[:, k]
        vsub = vel[idx]
        mu = vsub.mean(axis=1, keepdims=True)
        disp[s:e] = np.sqrt(((vsub - mu) ** 2).sum(-1).mean(axis=1))
    return disp, rad


def lin_mse(X: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    """Out-of-sample MSE and R^2 of a linear fit with bias, 50/50 split."""
    n = X.shape[0]
    perm = rng.permutation(n)
    tr, te = perm[: n // 2], perm[n // 2:]
    A = np.concatenate([X, np.ones((n, 1))], axis=1)
    coef, *_ = np.linalg.lstsq(A[tr], y[tr], rcond=None)
    mse = float(np.mean((A[te] @ coef - y[te]) ** 2))
    var = float(np.var(y[te]))
    return mse, 1.0 - mse / var


def cell_loo_mse(cell: np.ndarray, y: np.ndarray, ncell: int) -> float:
    """Leave-one-out MSE of the mean target of the *other* particles sharing a cell."""
    cnt = np.bincount(cell, minlength=ncell).astype(np.float64)
    tot = np.bincount(cell, weights=y, minlength=ncell)
    c, t = cnt[cell], tot[cell]
    ok = c > 1
    if not np.any(ok):
        return float("nan")
    loo = np.where(ok, (t - y) / np.maximum(c - 1.0, 1.0), float(y[~ok].mean()))
    return float(np.mean((loo - y) ** 2))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data_cache/camels_2M3.npz")
    ap.add_argument("--ns", type=int, nargs="+", default=[100_000, 1_000_000, 2_300_000])
    ap.add_argument("--grid-n", type=int, default=256)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    d = np.load(args.npz)
    pos_all = np.asarray(d["pos"], dtype=np.float64)
    vel_all = np.asarray(d["velocity"], dtype=np.float64)
    rho_all = np.asarray(d["true_density"], dtype=np.float64)
    y_all = np.log1p(np.clip(rho_all, 1e-6, None))
    box = float(d["box_len"])
    print(f"npz: {pos_all.shape[0]} particles, box_len={box:.4f}")

    rng = np.random.default_rng(args.seed)
    results = {}
    for n in args.ns:
        t0 = time.time()
        sel = np.sort(rng.choice(pos_all.shape[0], size=min(n, pos_all.shape[0]), replace=False))
        pos, vel, y = pos_all[sel], vel_all[sel], y_all[sel]
        speed = np.linalg.norm(vel, axis=1, keepdims=True)
        vz = vel[:, 2:3]
        disp, rad = knn_dispersion(pos, vel, k=args.k)

        floor = float(np.var(y))
        mse_speed, r2_speed = lin_mse(speed, y, rng)
        mse_vz, r2_vz = lin_mse(np.concatenate([speed, vz], axis=1), y, rng)
        mse_disp, r2_disp = lin_mse(np.concatenate([speed, disp[:, None]], axis=1), y, rng)

        g = np.clip((pos / box * args.grid_n).astype(np.int64), 0, args.grid_n - 1)
        cell = (g[:, 0] * args.grid_n + g[:, 1]) * args.grid_n + g[:, 2]
        mse_cell = cell_loo_mse(cell, y, args.grid_n ** 3)
        cnt = np.bincount(cell, minlength=args.grid_n ** 3)
        occ = cnt[cell]

        r = dict(n=int(pos.shape[0]), floor=floor,
                 mse_speed=mse_speed, r2_speed=r2_speed,
                 mse_speed_vz=mse_vz, r2_speed_vz=r2_vz,
                 mse_speed_disp=mse_disp, r2_speed_disp=r2_disp,
                 mse_cell_loo=mse_cell,
                 corr_disp_target=float(np.corrcoef(disp, y)[0, 1]),
                 mean_disp=float(disp.mean()), mean_8th_nbr_radius=float(rad.mean()),
                 mean_cell_occupancy=float(occ.mean()),
                 frac_cell_singleton=float(np.mean(occ == 1)),
                 secs=round(time.time() - t0, 1))
        results[str(n)] = r
        print(f"N={r['n']:>9,}  floor={floor:.6f}  |  lin[|v|]={mse_speed:.6f} (R2 {r2_speed:.4f})  "
              f"lin[|v|,vz]={mse_vz:.6f} (R2 {r2_vz:.4f})  "
              f"lin[|v|,disp]={mse_disp:.6f} (R2 {r2_disp:.4f})  "
              f"| cellLOO={mse_cell:.6f}  corr(disp,y)={r['corr_disp_target']:+.4f}")
        print(f"            mean disp={r['mean_disp']:.4f}  mean r8={r['mean_8th_nbr_radius']:.5f}  "
              f"cell occ mean={r['mean_cell_occupancy']:.2f} "
              f"singleton={100*r['frac_cell_singleton']:.1f}%  ({r['secs']}s)")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "results": results}, f, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
