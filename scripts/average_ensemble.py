#!/usr/bin/env python
"""Average saved HMMP val predictions across seeds (ensemble) and report ensemble MSE.

Usage:
    python scripts/average_ensemble.py outputs/ens_0.npz outputs/ens_1.npz \
        outputs/ens_2.npz outputs/ens_3.npz
"""
from __future__ import annotations

import argparse
import os

import numpy as np


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", help="paths to ensemble npz files")
    args = ap.parse_args()

    if not args.files:
        print("No files given.")
        return 1

    preds, target = [], None
    for f in sorted(args.files):
        if not os.path.exists(f):
            print(f"[warn] missing {f}, skipping")
            continue
        d = np.load(f)
        preds.append(d["val_pred"])
        target = d["val_target"]
    if not preds:
        print("No valid ensemble files.")
        return 1
    preds = np.stack(preds)  # (n_seeds, n_val)
    mean_pred = preds.mean(axis=0)
    single = [float(np.mean((p - target) ** 2)) for p in preds]
    ens = float(np.mean((mean_pred - target) ** 2))
    print(f"Ensembled {len(preds)} seeds / {target.shape[0]} val nodes")
    print(f"  per-seed MSE: {[round(s, 4) for s in single]}")
    print(f"  ENSEMBLE MSE: {ens:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
