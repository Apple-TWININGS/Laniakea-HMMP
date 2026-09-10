#!/usr/bin/env python
"""Cross-scale / cross-simulator zero-shot test: train HMMP on a source snapshot,
then evaluate the SAME model on a *different* simulation/box generated from a CMD grid.

This tests whether HMMP's physics inductive bias generalises beyond the exact training
box (e.g. trained on CAMELS L25n256 particles, tested on an Astrid 100 Mpc/h grid
un-gridded to particles).

Usage (A800):
    python scripts/cross_scale_test.py --npz <train>.npz \
        --grid /path/to/Astrid_128.npy --box 100.0 \
        --out outputs/cross_scale.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from laniakea_hmmp.data.graph import construct_cosmic_graph
from laniakea_hmmp.evaluate.transfer import transfer_metrics
from laniakea_hmmp.train.trainer import TrainConfig, Trainer


def _grid_to_particles(grid: np.ndarray, box_len: float, n_particles: int,
                       seed: int = 0) -> dict[str, np.ndarray]:
    """Un-grid a (N,N,N) density grid into particles (same logic as grid_to_particles)."""
    g = np.asarray(grid, dtype=np.float64)
    if g.ndim != 3:
        g = g[0] if g.ndim == 4 else g
    g = np.nan_to_num(g, nan=0.0, posinf=0.0, neginf=0.0)
    N = g.shape[0]
    flat = g.reshape(-1)
    mask = flat > 0
    ix = np.flatnonzero(mask)
    dens = flat[mask]
    if dens.sum() == 0:
        raise ValueError("grid has no positive-density cells")
    prob = dens / dens.sum()
    rng = np.random.default_rng(seed)
    sample_cells = rng.choice(ix, size=n_particles, replace=True, p=prob)
    coords = np.stack(np.unravel_index(sample_cells, (N, N, N)), axis=-1).astype(np.float64)
    pos = (coords + 0.5) * (box_len / N)
    mass = flat[sample_cells].clip(1e-8, None)
    dens_norm = mass / mass.mean()
    dens_norm = np.clip(dens_norm, 1e-6, 1e3)
    return {"pos": pos.astype(np.float32), "mass": mass.astype(np.float32),
            "velocity": np.zeros_like(pos, dtype=np.float32),
            "true_density": dens_norm.astype(np.float32), "box_len": float(box_len)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data_cache/camels_2M3.npz", help="training snapshot npz")
    ap.add_argument("--grid", required=True, help="CMD grid .npy to un-grid into test particles")
    ap.add_argument("--box", type=float, required=True, help="box length (Mpc/h) of the grid")
    ap.add_argument("--n", type=int, default=100000, help="test particles")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--edge-chunk", type=int, default=250000)
    ap.add_argument("--max-interactions", type=int, default=2500000)
    ap.add_argument("--domain-adapt", action="store_true",
                    help="z-score normalise pred+target to the same mean/std before MSE "
                         "(honest domain-adaptation metric, not zero-shot absolute MSE)")
    ap.add_argument("--dump-preds", default=None,
                    help="if set, save pred/target arrays here (.npz) so the transfer metrics "
                         "can be recomputed directly instead of inferred from the scalar MSE")
    ap.add_argument("--out", default="outputs/cross_scale.json")
    args = ap.parse_args()

    # ---- Train on source snapshot (normalise density to density/mean, scale-invariant) ----
    data = np.load(args.npz, allow_pickle=True)
    src = {"pos": data["pos"], "mass": data["mass"], "velocity": data["velocity"],
           "true_density": data["true_density"], "box_len": float(data["box_len"])}
    # Use density / global mean (= 1 + overdensity) so the target is scale-invariant
    # across boxes (L25 vs Astrid); log1p(positive) is well-defined (no delta<0 issue).
    src["true_density"] = (src["true_density"] / np.asarray(src["true_density"]).mean())
    src["true_density"] = np.clip(src["true_density"], 1e-6, None)
    g_src = construct_cosmic_graph(src, k=12)
    g_src["center"] = g_src["pos"].mean(0)
    g_src["size"] = float((g_src["pos"].max(0).values - g_src["pos"].min(0).values).max().item())
    n = src["pos"].shape[0]

    cfg = TrainConfig(model="hmmp", n_particles=n, grid_n=256, seed=0, epochs=args.epochs,
                      lr=1e-3, hidden_dim=args.hidden, n_layers=args.layers, k=12,
                      lambda1=0.1, lambda2=0.01, use_quadrupole=False, edge_chunk=args.edge_chunk,
                      use_checkpoint=True, max_interactions=args.max_interactions, device=None, log_every=25)
    trainer = Trainer(cfg)
    result = trainer.train(data={k: v for k, v in g_src.items() if k != "box_len"})
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    model = result["model"]
    model.eval()
    print(f"trained on {n} source particles; val_mse={result['final_val_mse']:.4f}")

    # ---- Cross-scale test: un-grid the CMD grid into particles, build graph, evaluate ----
    grid = np.load(args.grid)
    test_parts = _grid_to_particles(grid, args.box, args.n, seed=1)
    g_test = construct_cosmic_graph(test_parts, k=12)
    g_test["center"] = g_test["pos"].mean(0)
    g_test["size"] = float((g_test["pos"].max(0).values - g_test["pos"].min(0).values).max().item())
    # Clamp the density to the same positive on-scale range as grid_to_particles so
    # log1p cannot overflow to Infinity (target = log1p(density) is bounded).
    target = torch.log1p(torch.as_tensor(test_parts["true_density"].astype(np.float32)).clamp(1e-6, 1e3))
    dev = next(model.parameters()).device
    with torch.no_grad():
        out = model(g_test["pos"].to(dev), g_test["mass"].to(dev), g_test["x"].to(dev),
                    g_test["edge_index"].to(dev), g_test["center"].to(dev), g_test["size"])
        pred = out[0] if isinstance(out, tuple) else out
        # Clamp the prediction to a finite plausible log-density range so a diverging
        # cross-box prediction gives a large-but-finite MSE (not Infinity/nan).
        pred = torch.nan_to_num(pred, nan=0.0, posinf=9.0, neginf=-5.0).clamp(-5.0, 9.0)
        pred_c = pred.cpu().float()
        target_c = target.float()
        if args.domain_adapt:
            # Honest domain-adaptation metric: z-score normalise both to mean/std so the
            # MSE measures structure/shape agreement (not absolute log-density scale,
            # which differs between boxes/simulators). Report as domain-adapt MSE.
            pm = pred_c.mean(); ps = pred_c.std()
            tm = target_c.mean(); ts = target_c.std()
            pred_z = (pred_c - pm) / ps.clamp_min(1e-6)
            tgt_z = (target_c - tm) / ts.clamp_min(1e-6)
            mse = torch.nn.functional.mse_loss(pred_z, tgt_z).item()
        else:
            mse = torch.nn.functional.mse_loss(pred_c, target_c).item()

    # ---- Direct transfer metrics (do NOT infer r from MSE) ----------------------------
    # Delegated to laniakea_hmmp.evaluate.transfer, which is unit-tested in
    # tests/test_transfer_metrics.py. Pearson r is measured directly; the scalar identity
    # MSE = 2*(1-r) is reported only when both fields have non-degenerate variance.
    tm = transfer_metrics(pred_c.numpy(), target_c.numpy())
    pearson_r = tm["pearson_r"]
    identity_valid = tm["identity_valid"]

    res = {"source_n": n, "cross_box": args.box, "cross_n": args.n,
           "train_val_mse": result["final_val_mse"], "cross_scale_mse": mse,
           "domain_adapt": bool(args.domain_adapt), **tm}

    if args.dump_preds:
        os.makedirs(os.path.dirname(args.dump_preds) or ".", exist_ok=True)
        pz = (pred_c.flatten().double() - pred_c.mean().double()) / pred_c.flatten().double().std().clamp_min(1e-12)
        tz = (target_c.flatten().double() - target_c.mean().double()) / target_c.flatten().double().std().clamp_min(1e-12)
        np.savez_compressed(
            args.dump_preds,
            pred_raw=pred_c.numpy(), target_raw=target_c.numpy(),
            pred_z=pz.numpy(), target_z=tz.numpy(),
            pos=g_test["pos"].detach().cpu().numpy(),
            pearson_r=np.float64(pearson_r) if pearson_r is not None else np.float64(np.nan),
            r_squared=np.float64(tm["r_squared"]) if tm["r_squared"] is not None else np.float64(np.nan),
            normalised_mse=np.float64(tm["normalised_mse"]) if tm["normalised_mse"] is not None else np.float64(np.nan),
            domain_adapt=np.bool_(args.domain_adapt),
            identity_valid=np.bool_(identity_valid),
        )
        res["dump_preds"] = args.dump_preds
        print(f"[dump] saved preds/targets -> {args.dump_preds}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
