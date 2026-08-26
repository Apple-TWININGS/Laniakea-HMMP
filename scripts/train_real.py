#!/usr/bin/env python
"""Train HMMP on REAL CAMELS cosmological data (from a contract .npz).

Loads a saved CAMELS contract npz (or reads the HDF5 directly), builds the cosmic
graph, trains HMMP, and reports real MSE / power-spectrum metrics on genuine
cosmological structure (as opposed to the synthetic generator).

Usage:
    python scripts/train_real.py --snapshot data_cache/snapshot_014.hdf5 \
        --n 3000 --epochs 30 --out outputs/real_results.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from laniakea_hmmp.data.camels import CamelsSnapshotAdapter
from laniakea_hmmp.data.graph import construct_cosmic_graph
from laniakea_hmmp.train.trainer import TrainConfig, Trainer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="data_cache/snapshot_014.hdf5")
    ap.add_argument("--npz", default=None, help="use a saved contract npz instead of HDF5")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid-n", type=int, default=48)
    ap.add_argument("--out", default="outputs/real_results.json")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    # ---- Load real snapshot, derive a contract dict ----
    if args.npz and os.path.exists(args.npz):
        data = np.load(args.npz, allow_pickle=True)
        particles = {
            "pos": data["pos"].astype(np.float32),
            "mass": data["mass"].astype(np.float32),
            "velocity": data["velocity"].astype(np.float32),
            "true_density": data["true_density"].astype(np.float32),
            "box_len": float(data["box_len"]),
        }
        n_total = particles["pos"].shape[0]
        print(f"[real] loaded contract npz: {n_total} particles")
    else:
        ad = CamelsSnapshotAdapter(args.snapshot, max_particles=max(20000, args.n * 3), grid_n=args.grid_n, sigma=2.0)
        particles = ad.load()
        n_total = particles["pos"].shape[0]
        print(f"[real] loaded snapshot: {n_total} particles, box_len={particles['box_len']}")

    # Subsample to target N deterministically.
    if n_total > args.n:
        rng = np.random.default_rng(args.seed)
        sel = rng.choice(n_total, size=args.n, replace=False)
        particles["pos"] = particles["pos"][sel]
        particles["mass"] = particles["mass"][sel]
        particles["velocity"] = particles["velocity"][sel]
        particles["true_density"] = particles["true_density"][sel]

    g = construct_cosmic_graph(particles, k=args.k)
    # Data dict passed directly to the trainer (real cosmology, not synthetic).
    g["center"] = g["pos"].mean(0)
    g["size"] = float((g["pos"].max(0).values - g["pos"].min(0).values).max().item())
    g["box_len"] = float(particles["box_len"])
    train_data = {k: v for k, v in g.items() if k != "box_len"}
    train_data["box_len"] = float(particles["box_len"])

    cfg = TrainConfig(
        model="hmmp", n_particles=args.n, grid_n=args.grid_n, seed=args.seed,
        epochs=args.epochs, lr=1e-3, hidden_dim=32, n_layers=2, k=args.k,
        lambda1=0.1, lambda2=0.01, use_quadrupole=False, device="cpu", log_every=3,
    )
    trainer = Trainer(cfg)
    result = trainer.train(data=train_data)
    batch_data = result["data"]

    from laniakea_hmmp.train.evaluator import evaluate
    metrics = evaluate(result["model"], batch_data, torch.device("cpu"), n_perm=100, seed=args.seed)
    metrics["final_val_mse"] = result["final_val_mse"]
    metrics["dataset"] = "CAMELS L25n256 (real cosmology)"
    metrics["n_particles"] = args.n
    metrics["epochs"] = args.epochs

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print("\n=== REAL cosmological results ===")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
