#!/usr/bin/env python
"""Visual comparison of true vs HMMP-predicted log-density fields on real CAMELS.

Produces 3 panels:
  (1) true density field, (2) HMMP prediction, (3) residual (pred - true),
as a 2D slice (or thin slab sum) of the reconstructed field. This is the most
direct visual check that the reconstruction "looks like" the true cosmic web.

Usage (A800, after a training run that saves predictions):
    python scripts/plot_vis.py --npz data_cache/camels_2M3.npz \
        --seed 0 --epochs 200 --hidden 128 --layers 3 \
        --use-transformer --transformer-layers 1 --grid-n 96 --out figures/vis_slice.png
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from laniakea_hmmp.data.graph import construct_cosmic_graph
from laniakea_hmmp.train.trainer import TrainConfig, Trainer
from laniakea_hmmp.evaluate.power_spectrum import cic_grid


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data_cache/camels_2M3.npz")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--grid-n", type=int, default=96)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--edge-chunk", type=int, default=250000)
    ap.add_argument("--max-interactions", type=int, default=2500000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--use-transformer", action="store_true")
    ap.add_argument("--transformer-layers", type=int, default=1)
    ap.add_argument("--out", default="figures/vis_slice.png")
    args = ap.parse_args()

    data = np.load(args.npz, allow_pickle=True)
    particles = {"pos": data["pos"], "mass": data["mass"], "velocity": data["velocity"],
                 "true_density": data["true_density"], "box_len": float(data["box_len"])}
    g = construct_cosmic_graph(particles, k=12)
    g["center"] = g["pos"].mean(0)
    g["size"] = float((g["pos"].max(0).values - g["pos"].min(0).values).max().item())
    g["box_len"] = float(particles["box_len"])
    n = particles["pos"].shape[0]

    cfg = TrainConfig(model="hmmp", n_particles=n, grid_n=args.grid_n, seed=args.seed,
                      epochs=args.epochs, lr=1e-3, hidden_dim=args.hidden, n_layers=args.layers,
                      k=12, lambda1=0.1, lambda2=0.01, use_quadrupole=False,
                      edge_chunk=args.edge_chunk, use_checkpoint=True,
                      max_interactions=args.max_interactions, device=None, log_every=25,
                      use_transformer=args.use_transformer, transformer_layers=args.transformer_layers)
    trainer = Trainer(cfg)
    result = trainer.train(data={k: v for k, v in g.items() if k != "box_len"})
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model = result["model"]
    model.eval()

    dev = next(model.parameters()).device
    with torch.no_grad():
        out = model(g["pos"].to(dev), g["mass"].float().to(dev), g["x"].float().to(dev),
                    g["edge_index"].to(dev), g["center"].to(dev), g["size"])
        pred = out[0] if isinstance(out, tuple) else out
    pos_np = g["pos"].detach().cpu().numpy()
    # The model predicts log1p(true_density), so exp(pred)-1 ~ true_density. Use the SAME
    # field (true_density) for both grids so the scales match; do not use particle mass
    # (different units) for the true grid.
    true_dens = g["true_density"].detach().cpu().numpy() if "true_density" in g else g["mass"].detach().cpu().numpy()
    true_grid = cic_grid(pos_np, np.clip(true_dens, 1e-6, None), grid_n=args.grid_n,
                         box_len=float(particles["box_len"]))
    dens_pred = np.exp(np.clip(pred.detach().cpu().numpy(), -20.0, 20.0)) - 1.0
    pred_grid = cic_grid(pos_np, np.clip(dens_pred, 1e-6, None), grid_n=args.grid_n,
                         box_len=float(particles["box_len"]))

    # Central slab for visualisation.
    mid = args.grid_n // 2
    sl = slice(0, args.grid_n)
    t = true_grid[sl, sl, mid]
    p = pred_grid[sl, sl, mid]
    r = p - t

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    im0 = axes[0].imshow(t, origin="lower", cmap="inferno", aspect="auto")
    axes[0].set_title("True density field (slice)"); plt.colorbar(im0, ax=axes[0], shrink=0.8)
    im1 = axes[1].imshow(p, origin="lower", cmap="inferno", aspect="auto")
    axes[1].set_title("HMMP prediction (slice)"); plt.colorbar(im1, ax=axes[1], shrink=0.8)
    im2 = axes[2].imshow(r, origin="lower", cmap="RdBu_r", aspect="auto")
    axes[2].set_title("Residual (pred - true)"); plt.colorbar(im2, ax=axes[2], shrink=0.8)
    for ax in axes:
        ax.set_xlabel("x"); ax.set_ylabel("y")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"saved {args.out}  (grid_n={args.grid_n}, central slab)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
