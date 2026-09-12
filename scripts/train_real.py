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

# Reduce CUDA allocator fragmentation before torch is imported. Must precede torch.
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import json

import numpy as np
import torch

from laniakea_hmmp.data.camels import CamelsSnapshotAdapter
from laniakea_hmmp.data.graph import construct_cosmic_graph
from laniakea_hmmp.train.trainer import TrainConfig, Trainer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="data_cache/snapshot_014.hdf5")
    ap.add_argument("--npz", default=None, help="use a saved contract npz instead of HDF5")
    ap.add_argument("--max-particles", type=int, default=None,
                    help="max DM particles to load (None = all ~16.7M; 2300000 subsamples; 16777216 = full)")
    ap.add_argument("--n", type=int, default=None, help="optional: subsample further to exactly N nodes")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid-n", type=int, default=48)
    ap.add_argument("--query-batch", type=int, default=None,
                    help="cKDTree query batch (bounded memory for millions of nodes)")
    ap.add_argument("--edge-chunk", type=int, default=None,
                    help="bound per-edge message tensor (e.g. 2000000); avoids CUDA OOM at large N")
    ap.add_argument("--use-checkpoint", action="store_true", help="enable gradient checkpointing to save activation memory")
    ap.add_argument("--max-interactions", type=str, default=None,
                    help="bound the Barnes-Hut interaction list; use 'none' (or omit) for unlimited")
    ap.add_argument("--save-pred", default=None, help="save val pred+target npz (for ensemble averaging)")
    ap.add_argument("--theta", type=float, default=0.5, help="Barnes-Hut opening angle")
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-schedule", default="cosine", choices=["none", "cosine"])
    ap.add_argument("--use-transformer", action="store_true", help="append sparse graph-attention (HMMP + Sparse Transformer) layers")
    ap.add_argument("--transformer-layers", type=int, default=2)
    ap.add_argument("--loss-type", default="mse", choices=["mse", "weighted"],
                    help="'mse' (default) or 'weighted' (upweight high-density peaks; "
                         "counteracts the over-smoothing of the MSE objective)")
    ap.add_argument("--plot-path", default=None,
                    help="if set, save a true/pred/residual slice figure here")
    ap.add_argument("--out", default="outputs/real_results.json")
    args = ap.parse_args()

    # Normalise 'none'/'None' string -> Python None for unlimited interactions.
    if isinstance(args.max_interactions, str):
        if args.max_interactions.strip().lower() in ("none", "null", "unlimited", ""):
            args.max_interactions = None
        else:
            args.max_interactions = int(args.max_interactions)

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
        mp = args.max_particles  # None -> all particles
        ad = CamelsSnapshotAdapter(args.snapshot, max_particles=mp, grid_n=args.grid_n, sigma=2.0)
        particles = ad.load()
        n_total = particles["pos"].shape[0]
        print(f"[real] loaded snapshot: {n_total} particles, box_len={particles['box_len']}")

    # Optional: subsample to exactly N nodes.
    if args.n is not None and n_total > args.n:
        rng = np.random.default_rng(args.seed)
        sel = rng.choice(n_total, size=args.n, replace=False)
        for k in ("pos", "mass", "velocity", "true_density"):
            particles[k] = particles[k][sel]
        n_total = args.n

    g = construct_cosmic_graph(particles, k=args.k, query_batch=args.query_batch)
    # Data dict passed directly to the trainer (real cosmology, not synthetic).
    g["center"] = g["pos"].mean(0)
    g["size"] = float((g["pos"].max(0).values - g["pos"].min(0).values).max().item())
    g["box_len"] = float(particles["box_len"])
    train_data = {k: v for k, v in g.items() if k != "box_len"}
    train_data["box_len"] = float(particles["box_len"])

    cfg = TrainConfig(
        model="hmmp", n_particles=n_total, grid_n=args.grid_n, seed=args.seed,
        epochs=args.epochs, lr=args.lr, hidden_dim=args.hidden, n_layers=args.layers, k=args.k,
        theta=args.theta,
        lambda1=0.1, lambda2=0.01, use_quadrupole=False, edge_chunk=args.edge_chunk,
        use_checkpoint=args.use_checkpoint, max_interactions=args.max_interactions,
        lr_schedule=args.lr_schedule, use_transformer=args.use_transformer,
        transformer_layers=args.transformer_layers,
        density_weighted=(args.loss_type == "weighted"),
        device=None, log_every=3,
    )
    trainer = Trainer(cfg)
    result = trainer.train(data=train_data)
    batch_data = result["data"]

    from laniakea_hmmp.train.evaluator import evaluate
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    metrics = evaluate(result["model"], batch_data, dev, n_perm=100, seed=args.seed)
    metrics["final_val_mse"] = result["final_val_mse"]
    metrics["dataset"] = "CAMELS L25n256 (real cosmology)"
    metrics["n_particles"] = n_total
    metrics["epochs"] = args.epochs
    metrics["loss_type"] = args.loss_type
    # Record the FULL configuration, not just the metrics. Without this a finished run
    # cannot be attributed to a hidden width / layer count / opening angle after the fact,
    # so a result quoted in the paper becomes impossible to trace back to the run that
    # produced it. Mirrors the same block in scripts/train_real_dist.py.
    metrics["config"] = {
        "hidden": args.hidden,
        "layers": args.layers,
        "k": args.k,
        "grid_n": args.grid_n,
        "theta": args.theta,
        "lr": args.lr,
        "seed": args.seed,
        "use_checkpoint": bool(args.use_checkpoint),
        "loss_type": args.loss_type,
    }
    metrics["config_id"] = "n{0}_h{1}_l{2}_e{3}_{4}".format(
        n_total, args.hidden, args.layers, args.epochs, args.loss_type)

    if args.save_pred:
        # Save held-out validation pred + target for ensemble averaging.
        # Use a FIXED permutation (independent of the training seed) so that all
        # seeds save predictions on the SAME 10% validation nodes -> ensemble
        # averaging is aligned (otherwise each seed's val set differs).
        model = result["model"]
        d = batch_data
        n = d["pos"].shape[0]
        g = torch.Generator(device="cpu")
        g.manual_seed(42)  # fixed: identical val split across seeds
        perm = torch.randperm(n, generator=g, device="cpu")
        val_mask = torch.zeros(n, dtype=torch.bool)
        val_mask[perm[: max(1, n // 10)]] = True
        val_mask = val_mask.to(dev)
        model.eval()
        with torch.no_grad():
            out = model(d["pos"], d["mass"], d["x"], d["edge_index"], d["center"], d["size"])
            pred = out[0] if isinstance(out, tuple) else out
        target = torch.log1p(d["true_density"].clamp_min(1e-6)).float()
        np.savez(
            args.save_pred,
            val_pred=pred[val_mask].detach().cpu().numpy(),
            val_target=target[val_mask].detach().cpu().numpy(),
        )
        print(f"=> saved ensemble pred to {args.save_pred} (fixed val split)")

    # Optional true/pred/residual slice figure (mirrors train_real_dist.py). This is how the
    # hero figure is regenerated for a different loss/configuration without the distributed
    # script, e.g. `--loss-type weighted` to counter the over-smoothing of the MSE objective.
    if args.plot_path:
        try:
            import matplotlib
            matplotlib.use("Agg")
            from laniakea_hmmp.evaluate.figures import plot_true_pred_residual
            from laniakea_hmmp.evaluate.power_spectrum import cic_grid

            model = result["model"]
            d = batch_data
            model.eval()
            with torch.no_grad():
                out = model(d["pos"], d["mass"], d["x"], d["edge_index"], d["center"], d["size"])
                pred = out[0] if isinstance(out, tuple) else out
            pos_np = d["pos"].detach().cpu().numpy()
            true_dens = (d["true_density"].detach().cpu().numpy()
                         if "true_density" in d else d["mass"].detach().cpu().numpy())
            box = float(d.get("box_len", 25.0))
            true_grid = cic_grid(pos_np, np.clip(true_dens, 1e-6, None),
                                 grid_n=args.grid_n, box_len=box)
            dens_pred = np.exp(np.clip(pred.detach().cpu().numpy(), -20.0, 20.0)) - 1.0
            pred_grid = cic_grid(pos_np, np.clip(dens_pred, 1e-6, None),
                                 grid_n=args.grid_n, box_len=box)
            mid = args.grid_n // 2
            info = plot_true_pred_residual(true_grid, pred_grid, args.plot_path,
                                           grid_n=args.grid_n, box_len=box)
            metrics["figure"] = info
            print(f"[plot] saved {args.plot_path}  shared vmax={info['shared_true_pred_range'][1]:.3f}")
        except Exception as e:
            print(f"[plot] skipped: {type(e).__name__}: {e}")

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print("\n=== REAL cosmological results ===")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
