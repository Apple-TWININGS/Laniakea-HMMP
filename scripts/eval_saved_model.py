#!/usr/bin/env python
"""Evaluate a saved HMMP checkpoint and report peak-fidelity statistics.

Why this exists: the over-smoothing caused by the MSE objective is invisible in a
whole-field MSE, and re-training a 2.3M-node model just to measure it would be wasteful.
This script reloads a checkpoint written by ``--save-model`` and reports, for the same
held-out split:

  * val MSE (held-out 10%) and MSE over all nodes
  * how much of the true density in the densest cells the prediction recovers
    (top 0.1% and top 1% of true cells), as an absolute value and a recovered fraction
  * the power-spectrum error
  * optionally the true/pred/residual slice figure

Usage:
    python scripts/eval_saved_model.py --npz camels_2M3.npz \
        --model outputs/phys_weighted.pt --grid-n 256 --k 12 \
        --out outputs/eval_phys_weighted.json \
        --plot-path outputs/vis_eval_weighted.png
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from laniakea_hmmp.data.graph import construct_cosmic_graph
from laniakea_hmmp.evaluate.power_spectrum import cic_grid, power_spectrum, power_spectrum_error
from laniakea_hmmp.models.hmmp import HMMP


def peak_stats(true: np.ndarray, pred: np.ndarray) -> dict:
    """Recovered fraction of the densest cells (the over-smoothing metric)."""
    out: dict = {}
    for frac, label in ((0.001, "top0.1pct"), (0.01, "top1pct")):
        thr = float(np.quantile(true, 1.0 - frac))
        m = true >= thr
        if m.sum() < 10:
            continue
        t_mean, p_mean = float(true[m].mean()), float(pred[m].mean())
        out[label] = {
            "n_cells": int(m.sum()),
            "true_mean_logdensity": t_mean,
            "pred_mean_logdensity": p_mean,
            "recovered_fraction": (p_mean / t_mean) if t_mean != 0 else None,
            "bias": p_mean - t_mean,
        }
    out["true_max"] = float(true.max())
    out["pred_max"] = float(pred.max())
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--model", required=True, help="checkpoint from --save-model")
    ap.add_argument("--grid-n", type=int, default=256)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/eval_saved_model.json")
    ap.add_argument("--plot-path", default=None)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(args.model, map_location=dev, weights_only=False)
    cfg = ckpt.get("config", {})
    model = HMMP(
        node_dim=2,
        hidden_dim=cfg.get("hidden", 128),
        n_layers=cfg.get("layers", 3),
        use_quadrupole=False,
        max_leaf=16,
        max_depth=20,
        theta=0.5,
        edge_chunk=250000,
        use_checkpoint=False,
        max_interactions=None,
        use_transformer=cfg.get("use_transformer", False),
        transformer_layers=cfg.get("transformer_layers", 1),
    ).to(dev)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"[eval] loaded {args.model} (hidden={cfg.get('hidden')}, "
          f"transformer={cfg.get('use_transformer')}, loss_type={cfg.get('loss_type')})")

    data = np.load(args.npz, allow_pickle=True)
    particles = {"pos": data["pos"], "mass": data["mass"], "velocity": data["velocity"],
                 "true_density": data["true_density"], "box_len": float(data["box_len"])}
    g = construct_cosmic_graph(particles, k=args.k)
    g["center"] = g["pos"].mean(0)
    g["size"] = float((g["pos"].max(0).values - g["pos"].min(0).values).max().item())
    g["box_len"] = float(particles["box_len"])
    n = g["pos"].shape[0]

    # Seed the split the same way the training script does, so "held-out" means the same
    # nodes (seed must match the checkpoint's training seed).
    torch.manual_seed(cfg.get("seed", args.seed))
    perm = torch.randperm(n, device=dev)
    val_mask = torch.zeros(n, dtype=torch.bool, device=dev)
    val_mask[perm[: max(1, n // 10)]] = True

    target = torch.log1p(g["true_density"].clamp_min(1e-6)).float().to(dev)
    with torch.no_grad():
        out = model(g["pos"].to(dev), g["mass"].float().to(dev), g["x"].float().to(dev),
                    g["edge_index"].to(dev), g["center"].to(dev), g["size"])
    pred = out[0] if isinstance(out, tuple) else out

    mse_val = float(torch.nn.functional.mse_loss(pred[val_mask], target[val_mask]).item())
    mse_all = float(torch.nn.functional.mse_loss(pred, target).item())
    true_np = target.detach().cpu().numpy()
    pred_np = pred.detach().cpu().numpy()
    stats = peak_stats(true_np, pred_np)

    res = {
        "model_path": args.model,
        "config": cfg,
        "n_particles": int(n),
        "val_mse_heldout": mse_val,
        "mse_all_nodes": mse_all,
        "peak_stats": stats,
    }
    print(f"[eval] val(heldout)={mse_val:.6f}  all={mse_all:.6f}")
    for k_, v in stats.items():
        if isinstance(v, dict):
            print(f"[eval]   {k_}: recovered={v['recovered_fraction']:.4f} bias={v['bias']:+.4f}")
    print(f"[eval]   true_max={stats['true_max']:.3f} pred_max={stats['pred_max']:.3f}")

    try:
        pos_np = g["pos"].detach().cpu().numpy()
        box = float(g.get("box_len", 25.0))
        d_pred = np.clip(np.exp(np.clip(pred_np, -20, 20)) - 1.0, 1e-6, None)
        kp, pp = power_spectrum(pos_np, d_pred, grid_n=48, box_len=box)
        kt, pt = power_spectrum(pos_np, g["mass"].detach().cpu().numpy(), grid_n=48, box_len=box)
        res["power_spectrum_error"] = power_spectrum_error(kp, pp, kt, pt)
        print(f"[eval] P(k) error={res['power_spectrum_error']:.6f}")
    except Exception as e:  # noqa: BLE001
        print(f"[eval] P(k) skipped: {type(e).__name__}: {e}")

    if args.plot_path:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            pos_np = g["pos"].detach().cpu().numpy()
            true_d = (g["true_density"].detach().cpu().numpy()
                      if "true_density" in g else g["mass"].detach().cpu().numpy())
            box = float(g.get("box_len", 25.0))
            tg = cic_grid(pos_np, np.clip(true_d, 1e-6, None), grid_n=args.grid_n, box_len=box)
            pg = cic_grid(pos_np, np.clip(np.exp(np.clip(pred_np, -20, 20)) - 1.0, 1e-6, None),
                          grid_n=args.grid_n, box_len=box)
            mid = args.grid_n // 2
            t, p = tg[..., mid], pg[..., mid]
            fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
            im0 = axes[0].imshow(t, origin="lower", cmap="inferno", aspect="auto")
            axes[0].set_title("True"); plt.colorbar(im0, ax=axes[0], shrink=0.8)
            im1 = axes[1].imshow(p, origin="lower", cmap="inferno", aspect="auto")
            axes[1].set_title("HMMP pred"); plt.colorbar(im1, ax=axes[1], shrink=0.8)
            im2 = axes[2].imshow(p - t, origin="lower", cmap="RdBu_r", aspect="auto")
            axes[2].set_title("Residual"); plt.colorbar(im2, ax=axes[2], shrink=0.8)
            for ax in axes:
                ax.set_xlabel("x"); ax.set_ylabel("y")
            os.makedirs(os.path.dirname(args.plot_path) or ".", exist_ok=True)
            plt.tight_layout(); plt.savefig(args.plot_path, dpi=150); plt.close(fig)
            print(f"[plot] saved {args.plot_path}")
            res["plot_path"] = args.plot_path
        except Exception as e:  # noqa: BLE001
            print(f"[plot] skipped: {type(e).__name__}: {e}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
