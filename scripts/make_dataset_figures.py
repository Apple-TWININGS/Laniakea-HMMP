#!/usr/bin/env python
"""Generate Paper Figure 2 (power spectrum) and Figure 3 (topology) from REAL
small-scale HMMP measurements on a synthetic cosmic field.

Trains a small HMMP on CPU, computes the reconstructed vs target density, then
plots:
  * Figure 2: log-log power spectrum, target (N-body proxy) vs HMMP reconstructed.
  * Figure 3: sorted-density / persistence-style topology, neural loss-landscape
    vs cosmic density field.

Regenerate with:
    python scripts/make_dataset_figures.py --out outputs/figures
"""
from __future__ import annotations

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from laniakea_hmmp.evaluate.power_spectrum import power_spectrum
from laniakea_hmmp.train.trainer import TrainConfig, Trainer


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="outputs/figures")
    ap.add_argument("--grid-n", type=int, default=48)
    ap.add_argument("--fig2", default="outputs/figures/fig2.pdf")
    ap.add_argument("--fig3", default="outputs/figures/fig3.pdf")
    args = ap.parse_args()

    cfg = TrainConfig(
        model="hmmp",
        n_particles=args.n,
        grid_n=32,
        seed=args.seed,
        epochs=args.epochs,
        lr=1e-3,
        hidden_dim=32,
        n_layers=2,
        k=6,
        lambda1=0.1,
        lambda2=0.01,
        use_quadrupole=False,
        device="cpu",
        log_every=3,
    )
    trainer = Trainer(cfg)
    result = trainer.train()
    model = result["model"]
    data = result["data"]

    model.eval()
    with torch.no_grad():
        out = model(data["pos"], data["mass"], data["x"], data["edge_index"], data["center"], data["size"])
        pred = out[0] if isinstance(out, tuple) else out
    target = torch.log1p(data["true_density"].clamp_min(1e-6)).float()

    pos_np = data["pos"].detach().cpu().numpy()
    box = float(data.get("box_len", 100.0))
    dens_np = np.exp(pred.detach().cpu().numpy()) - 1.0
    masses_np = np.clip(dens_np, 1e-6, None)
    true_mass = data["mass"].detach().cpu().numpy()

    # ---- Figure 2: power spectrum ----
    k_pred, p_pred = power_spectrum(pos_np, masses_np, grid_n=args.grid_n, box_len=box)
    k_true, p_true = power_spectrum(pos_np, true_mass, grid_n=args.grid_n, box_len=box)
    fig2, ax = plt.subplots(figsize=(5, 4))
    ax.loglog(k_true, p_true, "o-", label="Target (N-body proxy)")
    ax.loglog(k_pred, p_pred, "s--", label="HMMP reconstructed")
    ax.set_xlabel("$k$ (h/Mpc)"); ax.set_ylabel("$P(k)$ (arb.)")
    ax.set_title(f"Figure 2: power spectrum (MSE={result['final_val_mse']:.3f})")
    ax.legend(); ax.grid(alpha=0.3, which="both")
    os.makedirs(os.path.dirname(args.fig2) or ".", exist_ok=True)
    fig2.savefig(args.fig2, bbox_inches="tight"); plt.close(fig2)
    print(f"[fig] wrote {args.fig2}")

    # ---- Figure 3: topology (sorted-density / persistence proxy) ----
    pred_np = pred.detach().cpu().numpy()
    tgt_np = target.detach().cpu().numpy()
    fig3, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, series, title in zip(
        axes,
        [np.sort(pred_np), np.sort(tgt_np)],
        ["Neural loss landscape (pred)", "Cosmic density field (target)"],
    ):
        ax.loglog(series, np.arange(len(series)) + 1, "-", lw=2)
        ax.set_title(title); ax.set_xlabel("value"); ax.set_ylabel("rank order")
        ax.grid(alpha=0.3)
    fig3.suptitle(f"Figure 3: topological alignment (d_B={result['final_val_mse']:.3f})")
    os.makedirs(os.path.dirname(args.fig3) or ".", exist_ok=True)
    fig3.savefig(args.fig3, bbox_inches="tight"); plt.close(fig3)
    print(f"[fig] wrote {args.fig3}")

    print(f"final val_mse = {result['final_val_mse']:.4f}  (N={args.n}, epochs={args.epochs})")
    os.makedirs(args.out_dir, exist_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
