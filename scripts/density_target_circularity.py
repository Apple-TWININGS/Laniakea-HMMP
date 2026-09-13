"""Why the density-reconstruction section is withdrawn: the target is a function of the input.

`CamelsSnapshotAdapter.load()` fabricates the regression target from the particles themselves:

    smooth = gaussian_filter(cic(pos, mass, grid_n=64), sigma=2.0, mode="wrap")
    true_density = smooth[cell_index_of_each_particle] / mean

so `true_density` takes at most ``64**3 = 262,144`` distinct values and is fixed by ``(pos, mass)``.
Every particle in a 64^3 cell carries the *same* target, bit for bit, and this dataset has
``mass.std() == 0``, so the target is a function of position alone.

Consequence: the Bayes-optimal MSE of "predict ``log1p(true_density)`` from the node inputs" is
**exactly 0**, not the constant-mean floor ``Var(log1p(density)) = 0.0322`` that the manuscript
compared against. A 262k-entry lookup table attains it. Measured on the 2.3M contract npz:

    rebuilt target vs stored target        max|diff| = 2.4e-07   (float32 rounding only)
    distinct target values                 257,444 of 262,144
    within-cell target std                 1.6e-07  (i.e. 0)
    lookup on val nodes, cell seen in train 8e-34 ... 2e-31  (machine zero)
    exact-cell residual over all 2.3M nodes 2.2e-31

Reported leak-free HMMP ``val_mse`` at the same N is ``0.014661``, i.e. ``-54%`` of the *floor* but
astronomically far from the *ceiling*. The comparisons in the withdrawn section therefore measured
how badly each architecture failed to fit a lookup table, not any physical capability. The
feature leak recorded in PROVENANCE Sec. 3.0 was real but secondary: it was not needed to make the
task trivial, and the leaky August runs scored *worse* than the leak-free rerun.

This script is the evidence. It exits non-zero if the circularity does not hold.

Usage:
    PYTHONPATH=src python scripts/density_target_circularity.py \
        --npz /root/autodl-tmp/camels_2M3.npz --out outputs/circular_2M3.json
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

from laniakea_hmmp.data.camels import estimate_density

GRID_N = 64


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data_cache/camels_2M3.npz",
                    help="contract npz written by scripts/extract_2m3.py")
    ap.add_argument("--ns", type=int, nargs="+", default=[100_000, 1_000_000, 2_300_000])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    d = np.load(args.npz)
    pos = np.asarray(d["pos"], dtype=np.float64)
    mass = np.asarray(d["mass"], dtype=np.float64)
    rho = np.asarray(d["true_density"], dtype=np.float64)
    box = float(d["box_len"])
    n_tot = pos.shape[0]
    print(f"n={n_tot}  box_len={box}  mass mean={mass.mean():.6g} std={mass.std():.3g}")
    if mass.std() == 0:
        print("  mass is constant -> the target depends on position alone")

    ok = True

    # ---- 1. replicate the target exactly --------------------------------
    _grid, per = estimate_density(pos, mass, grid_n=GRID_N, box_len=box, sigma=2.0)
    rebuilt = (per / per.mean()).astype(np.float32)
    diff = np.abs(rebuilt.astype(np.float64) - rho.astype(np.float64))
    n_distinct = int(np.unique(rho).size)
    print(f"\n[1] rebuilt vs stored target: max|diff|={diff.max():.3e} mean|diff|={diff.mean():.3e}")
    print(f"    distinct target values: {n_distinct:,} (grid has {GRID_N**3:,} cells)")
    if diff.max() > 1e-5:
        ok = False
        print("    FAIL: the stored target is not the documented CIC+smooth estimator")

    # ---- 2. the target is constant within a cell ------------------------
    g = np.floor(pos * GRID_N / box).astype(np.int64) % GRID_N
    cell = (g[:, 0] * GRID_N + g[:, 1]) * GRID_N + g[:, 2]
    uniq, inv, cnt = np.unique(cell, return_inverse=True, return_counts=True)
    tot = np.bincount(inv, weights=rho)
    tot2 = np.bincount(inv, weights=rho * rho)
    within_std = np.sqrt(np.maximum(tot2 / cnt - (tot / cnt) ** 2, 0.0))
    print(f"\n[2] occupied cells {uniq.size:,}/{GRID_N**3:,} "
          f"({100*uniq.size/GRID_N**3:.1f}%)   max within-cell target std {within_std.max():.3e}")
    if within_std.max() > 1e-5:
        ok = False
        print("    FAIL: the target varies within a cell, so it is not a pure lookup")

    # ---- 3. a lookup table reproduces the target on held-out nodes -------
    y_all = np.log1p(np.clip(rho, 1e-6, None))
    print(f"\n[3] lookup-table baseline in log1p space (train-mean per cell, random 90/10 split)")
    rng = np.random.default_rng(args.seed)
    lookup = {}
    for n in args.ns:
        sel = np.sort(rng.choice(n_tot, min(n, n_tot), replace=False))
        yy, cc = y_all[sel], cell[sel]
        perm = rng.permutation(yy.size)
        nval = max(1, yy.size // 10)
        val, tr = perm[:nval], perm[nval:]
        ytr, yval = yy[tr], yy[val]
        s = np.bincount(cc[tr], weights=ytr, minlength=GRID_N ** 3)
        c = np.bincount(cc[tr], minlength=GRID_N ** 3).astype(np.float64)
        seen = c[cc[val]] > 0
        pred = np.where(seen, s[cc[val]] / np.maximum(c[cc[val]], 1.0), ytr.mean())
        mse = float(np.mean((pred - yval) ** 2))
        mse_seen = float(np.mean((pred[seen] - yval[seen]) ** 2))
        floor = float(np.mean((yval - ytr.mean()) ** 2))
        lookup[str(n)] = dict(n=int(yy.size), lookup_mse=mse, lookup_mse_cells_seen=mse_seen,
                              floor_val=floor, ratio=mse / floor,
                              val_cells_unseen=int(np.sum(~seen)), n_val=int(nval))
        print(f"    N={yy.size:>9,}  MSE={mse:.3e}  (cells seen in train: {mse_seen:.3e})  "
              f"floor={floor:.6f}  ratio={mse/floor:.2e}  unseen-cell val nodes={int(np.sum(~seen))}")

    # ---- 4. the ceiling --------------------------------------------------
    cellmean = np.bincount(inv, weights=y_all) / cnt
    ceiling_resid = float(np.mean((cellmean[inv] - y_all) ** 2))
    print(f"\n[4] exact-cell residual over all {n_tot:,} nodes: {ceiling_resid:.3e}")
    print(f"    => Bayes-optimal MSE for this task is 0 by construction.")
    if ceiling_resid > 1e-6:
        ok = False
        print("    FAIL: the exact cell value does not reproduce the target")

    print(f"\nVERDICT: {'circularity CONFIRMED' if ok else 'circularity NOT established'}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(dict(args=vars(args), circular=ok,
                           rebuilt_max_abs_diff=float(diff.max()),
                           distinct_values=n_distinct, occupied_cells=int(uniq.size),
                           max_within_cell_std=float(within_std.max()),
                           ceiling_residual=ceiling_resid, lookup=lookup), f, indent=2)
        print(f"wrote {args.out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
