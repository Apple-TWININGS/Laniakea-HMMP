#!/usr/bin/env python
"""Ensemble training for HMMP on REAL CAMELS data.

Trains several seeds of the same HMMP (each on a single GPU), saves each seed's
held-out validation predictions + targets, then averages the predictions across
seeds (an ensemble) and reports the ensemble MSE. This is a cheap way to use
multiple A800s without multi-GPU sharding: each GPU runs one seed independently.

Launch the seeds in parallel (one GPU each), e.g.:
    for i in 0 1 2 3; do
      CUDA_VISIBLE_DEVICES=$i python scripts/ensemble_train.py \
        --npz data_cache/camels_2M3.npz --seed $i --epochs 100 ...
    done
Then: python scripts/ensemble_train.py --average outputs/ens_*.npz
"""
from __future__ import annotations

import argparse
import glob
import json as _json
import os

import numpy as np
import torch

from laniakea_hmmp.data.camels import CamelsSnapshotAdapter
from laniakea_hmmp.data.graph import construct_cosmic_graph
from laniakea_hmmp.train.trainer import TrainConfig, Trainer


def _build_data(args, particles):
    g = construct_cosmic_graph(particles, k=args.k, query_batch=args.query_batch)
    g["center"] = g["pos"].mean(0)
    g["size"] = float((g["pos"].max(0).values - g["pos"].min(0).values).max().item())
    g["box_len"] = float(particles["box_len"])
    return {k: v for k, v in g.items()}, particles  # no box_len


def train_one(args, particles, device):
    g, _ = _build_data(args, particles)
    cfg = TrainConfig(
        model="hmmp", n_particles=particles["pos"].shape[0], grid_n=args.grid_n, seed=args.seed,
        epochs=args.epochs, lr=args.lr, hidden_dim=args.hidden, n_layers=args.layers, k=args.k,
        lambda1=0.1, lambda2=0.01, use_quadrupole=False, edge_chunk=args.edge_chunk,
        use_checkpoint=args.use_checkpoint, max_interactions=args.max_interactions,
        device=device, log_every=999,
    )
    t = Trainer(cfg)
    result = t.train(data=g)
    model = result["model"]
    data = result["data"]

    # Held-out validation nodes (10% of nodes), same seed split as trainer.
    n = data["pos"].shape[0]
    perm = torch.randperm(n, device=torch.device(device))
    val_mask = torch.zeros(n, dtype=torch.bool, device=torch.device(device))
    val_mask[perm[: max(1, n // 10)]] = True

    model.eval()
    with torch.no_grad():
        out = model(data["pos"], data["mass"], data["x"], data["edge_index"], data["center"], data["size"])
        pred = out[0] if isinstance(out, tuple) else out
    target = torch.log1p(data["true_density"].clamp_min(1e-6)).float()

    # Save val-node pred + target for ensemble averaging.
    out_path = os.path.expanduser(f"outputs/ens_{args.seed}.npz")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    np.savez(
        out_path,
        val_pred=pred[val_mask].detach().cpu().numpy(),
        val_target=target[val_mask].detach().cpu().numpy(),
    )
    print(f"[ensemble] seed {args.seed}: saved {out_path}  final_val_mse={result['final_val_mse']:.4f}")
    return result["final_val_mse"]


def average(patterns):
    """Average the saved val predictions across seeds and report ensemble MSE."""
    files = []
    for pat in patterns:
        files.extend(glob.glob(os.path.expanduser(pat)))
    files = sorted(set(files))
    if not files:
        print("No ensemble npz files found (patterns:", patterns, ")")
        return 1
    preds, targs = [], None
    for f in files:
        d = np.load(f)
        preds.append(d["val_pred"])
        targs = d["val_target"] if targs is None else targs
    preds = np.stack(preds)  # (n_seeds, n_val)
    mean_pred = preds.mean(axis=0)
    mse = float(np.mean((mean_pred - targs) ** 2))
    single = [float(np.mean((p - targs) ** 2)) for p in preds]
    print(f"Ensembled {len(files)} seeds:")
    print(f"  per-seed MSE: {[round(s, 4) for s in single]}")
    print(f"  ENSEMBLE MSE (avg pred): {mse:.4f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data_cache/camels_2M3.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--grid-n", type=int, default=256)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--query-batch", type=int, default=500000)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--edge-chunk", type=int, default=500000)
    ap.add_argument("--use-checkpoint", action="store_true")
    ap.add_argument("--max-interactions", type=int, default=5000000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--average", nargs="+", default=None, help="patterns of npz to average")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    if args.average:
        return average(args.average)

    if os.path.exists(args.npz):
        data = np.load(args.npz, allow_pickle=True)
        particles = {"pos": data["pos"], "mass": data["mass"], "velocity": data["velocity"],
                     "true_density": data["true_density"], "box_len": float(data["box_len"])}
    else:
        ad = CamelsSnapshotAdapter("data_cache/snapshot_014.hdf5", max_particles=args.max_particles,
                                   grid_n=args.grid_n, sigma=2.0)
        particles = ad.load()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    train_one(args, particles, device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
