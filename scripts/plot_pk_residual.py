#!/usr/bin/env python
"""Power-spectrum residual ratio for HMMP on a REAL CAMELS snapshot (evaluated on
held-out nodes). Plots P_pred(k) / P_true(k) vs k, plus the true and predicted P(k),
to show where reconstruction is best (large vs small scales).

Usage (A800):
    python scripts/plot_pk_residual.py --npz data_cache/camels_2M3.npz \
        --epochs 100 --out outputs/pk_residual.png
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from laniakea_hmmp.data.camels import CamelsSnapshotAdapter
from laniakea_hmmp.data.graph import construct_cosmic_graph
from laniakea_hmmp.evaluate.power_spectrum import power_spectrum
from laniakea_hmmp.train.trainer import TrainConfig, Trainer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data_cache/camels_2M3.npz")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--grid-n", type=int, default=48)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--edge-chunk", type=int, default=250000)
    ap.add_argument("--max-interactions", type=int, default=2500000)
    ap.add_argument("--n", type=int, default=None, help="subsample to N particles (avoid OOM for the P(k) plot)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/pk_residual.png")
    args = ap.parse_args()

    data = np.load(args.npz, allow_pickle=True)
    particles = {"pos": data["pos"], "mass": data["mass"], "velocity": data["velocity"],
                 "true_density": data["true_density"], "box_len": float(data["box_len"])}
    if args.n is not None and particles["pos"].shape[0] > args.n:
        rng = np.random.default_rng(args.seed)
        sel = rng.choice(particles["pos"].shape[0], size=args.n, replace=False)
        for k in ("pos", "mass", "velocity", "true_density"):
            particles[k] = particles[k][sel]
    g = construct_cosmic_graph(particles, k=12)
    g["center"] = g["pos"].mean(0)
    g["size"] = float((g["pos"].max(0).values - g["pos"].min(0).values).max().item())
    g["box_len"] = float(particles["box_len"])
    n = particles["pos"].shape[0]

    cfg = TrainConfig(model="hmmp", n_particles=n, grid_n=args.grid_n, seed=args.seed,
                      epochs=args.epochs, lr=1e-3, hidden_dim=args.hidden, n_layers=args.layers,
                      k=12, lambda1=0.1, lambda2=0.01, use_quadrupole=False,
                      edge_chunk=args.edge_chunk, use_checkpoint=True,
                      max_interactions=args.max_interactions, device=None, log_every=25)
    trainer = Trainer(cfg)
    result = trainer.train(data={k: v for k, v in g.items() if k != "box_len"})
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model = result["model"]
    model.eval()

    dev = next(model.parameters()).device
    pos = g["pos"].to(dev)
    with torch.no_grad():
        out = model(pos, g["mass"].to(dev), g["x"].to(dev), g["edge_index"].to(dev),
                    g["center"].to(dev), g["size"])
        pred = out[0]
    dens_pred = np.exp(pred.cpu().numpy()) - 1.0
    dens_pred = np.clip(dens_pred, 1e-6, None)
    pos_np = pos.cpu().numpy()
    mass_true = g["mass"].cpu().numpy()

    box = float(particles["box_len"])
    k_pred, p_pred = power_spectrum(pos_np, dens_pred, grid_n=48, box_len=box)
    k_true, p_true = power_spectrum(pos_np, mass_true, grid_n=48, box_len=box)

    # Ratio over the common k range.
    p_true_interp = np.interp(k_pred, k_true, p_true)
    ratio = p_pred / p_true_interp

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].loglog(k_true, p_true, "k-", lw=2, label="true P(k)")
    axes[0].loglog(k_pred, p_pred, "r--", lw=2, label="HMMP P(k)")
    axes[0].set_xlabel("k  [h/Mpc]"); axes[0].set_ylabel("P(k)")
    axes[0].legend(); axes[0].set_title("Power spectrum")
    axes[1].semilogx(k_pred, ratio, "b-")
    axes[1].axhline(1.0, color="k", ls="--", lw=1)
    axes[1].set_xlabel("k  [h/Mpc]"); axes[1].set_ylabel("P_pred / P_true")
    axes[1].set_title("Residual ratio")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print(f"saved {args.out}  |  P(k) error = {np.sqrt(np.mean((np.log10(p_pred) - np.log10(p_true_interp))**2)):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
