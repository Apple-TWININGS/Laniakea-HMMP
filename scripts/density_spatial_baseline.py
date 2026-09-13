"""Position-only baselines for the withdrawn density-reconstruction task.

Two baselines that train nothing and see no velocity information:

  * k-NN smoother   - predict a held-out node's target by the mean target of its k nearest
                      *training* neighbours in position space (no features, no operator, no HMMP)
  * cell mean       - the same at 256^3 grid resolution

They answer "how much of the reported MSE is just interpolation of a smooth field?". Measured on
the 2.3M CAMELS contract npz (random 90/10 node split, matching the trainer):

    N = 100,000    floor 0.033038   best kNN(k=8)  0.000672  (0.020x floor)
    N = 1,000,000  floor 0.032297   best kNN(k=8)  0.000331  (0.010x floor)
    N = 2,300,000  floor 0.032279   best kNN(k=4)  0.000255  (0.008x floor)

The reported leak-free HMMP ``val_mse`` at 2.3M is ``0.014661``: a trivial nearest-neighbour lookup
in position space beats it by **58x**. Combined with ``scripts/density_target_circularity.py``
(ceiling = 0 exactly), the conclusion is that the reported numbers measure model error against a
task whose answer is a lookup table, not a physical capability.

The kNN MSE *decreases* with N, tracking the shrinking neighbour radius - i.e. it is a sampling
effect, not evidence that any operator is learning anything.

Usage:
    python scripts/density_spatial_baseline.py --npz /root/autodl-tmp/camels_2M3.npz
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from scipy.spatial import cKDTree

KS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data_cache/camels_2M3.npz")
    ap.add_argument("--ns", type=int, nargs="+", default=[100_000, 1_000_000, 2_300_000])
    ap.add_argument("--grid-n", type=int, default=256)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    d = np.load(args.npz)
    pos_all = np.asarray(d["pos"], dtype=np.float64)
    rho_all = np.asarray(d["true_density"], dtype=np.float64)
    y_all = np.log1p(np.clip(rho_all, 1e-6, None))
    box = float(d["box_len"])
    print(f"npz: {pos_all.shape[0]} particles, box_len={box:.4f}")

    rng = np.random.default_rng(args.seed)
    results = {}
    for n in args.ns:
        t0 = time.time()
        sel = np.sort(rng.choice(pos_all.shape[0], size=min(n, pos_all.shape[0]), replace=False))
        pos, y = pos_all[sel], y_all[sel]

        perm = rng.permutation(pos.shape[0])
        nval = max(1, int(args.val_frac * pos.shape[0]))
        val, tr = perm[:nval], perm[nval:]
        ytr, yval = y[tr], y[val]
        floor = float(np.mean((yval - ytr.mean()) ** 2))

        tree = cKDTree(pos[tr])
        kmax = min(max(KS), tr.size)
        _, idx = tree.query(pos[val], k=kmax, workers=-1)

        line = {"n": int(pos.shape[0]), "n_train": int(tr.size), "n_val": int(val.size),
                "floor_val": floor}
        for k in KS:
            if k > kmax:
                continue
            pred = ytr[idx[:, :k]].mean(axis=1)
            mse = float(np.mean((pred - yval) ** 2))
            line[f"knn{k}"] = mse
            line[f"knn{k}_vs_floor"] = mse / floor

        g = np.clip((pos / box * args.grid_n).astype(np.int64), 0, args.grid_n - 1)
        cell = (g[:, 0] * args.grid_n + g[:, 1]) * args.grid_n + g[:, 2]
        ncell = args.grid_n ** 3
        cnt = np.bincount(cell[tr], minlength=ncell).astype(np.float64)
        tot = np.bincount(cell[tr], weights=ytr, minlength=ncell)
        cval = cnt[cell[val]]
        ok = cval > 0
        pred_cell = np.where(ok, tot[cell[val]] / np.maximum(cval, 1.0), ytr.mean())
        line["cell_train_mean"] = float(np.mean((pred_cell - yval) ** 2))
        line["secs"] = round(time.time() - t0, 1)
        results[str(n)] = line

        best = min((k for k in KS if k <= kmax), key=lambda k: line[f"knn{k}"])
        print(f"\nN={n:>9,}  floor={floor:.6f}")
        for k in KS:
            if k > kmax:
                continue
            mark = "   <-- best" if k == best else ""
            print(f"   k={k:<4d} {line[f'knn{k}']:.6f}  ({line[f'knn{k}_vs_floor']:.3f}x floor){mark}")
        print(f"   train-only {args.grid_n}^3 cell mean: {line['cell_train_mean']:.6f} "
              f"({line['cell_train_mean']/floor:.3f}x)   ({line['secs']}s)")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"args": vars(args), "results": results}, f, indent=2)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
