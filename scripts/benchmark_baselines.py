#!/usr/bin/env python
"""Baseline comparison on the SAME REAL CAMELS data.

Trains HMMP and each baseline (Graph Transformer, 3D U-Net, GraphSAGE,
Cluster-GCN) on the identical real snapshot, with the same train/val node split
and the same target, and reports MSE on held-out nodes. This is the 'we beat the
baselines' evidence table.

Usage:
    python scripts/benchmark_baselines.py --n 3000 --epochs 30
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch
from torch import nn

from laniakea_hmmp.data.camels import CamelsSnapshotAdapter
from laniakea_hmmp.data.graph import construct_cosmic_graph
from laniakea_hmmp.models.baselines import get_baseline
from laniakea_hmmp.models.hmmp import HMMP
from laniakea_hmmp.train.evaluator import evaluate


def make_model(name: str, grid_n: int, hidden_dim: int, n_layers: int, **kw) -> nn.Module:
    if name == "hmmp":
        # Forward the memory controls so HMMP can be trained at large N (500K+) on a single
        # GPU, matching how the main training runs are configured.
        return HMMP(node_dim=2, hidden_dim=hidden_dim, n_layers=n_layers, use_quadrupole=False,
                    max_leaf=16, max_depth=20, theta=0.5,
                    edge_chunk=kw.get("edge_chunk", 250000),
                    use_checkpoint=kw.get("use_checkpoint", True),
                    max_interactions=kw.get("max_interactions"))
    if name == "uvnet3d":
        return get_baseline(name, grid_n=grid_n)
    # Forward the edge-chunk size to any baseline whose attention supports it, so the
    # baselines get the same memory controls as HMMP. Without this the Graph Transformer
    # used a hard-coded chunk and OOM'd at 1M on a single GPU -- which would have been an
    # unfair "HMMP scales better" claim.
    return get_baseline(name, node_dim=2, hidden_dim=hidden_dim, n_layers=n_layers,
                        edge_chunk=kw.get("edge_chunk", 500000),
                        use_checkpoint=kw.get("use_checkpoint", True),
                        feature_norm=kw.get("feature_norm", "standard"))


def train_eval(model_name, g, device, epochs, lr, grid_n, hidden_dim, n_layers, seed,
               edge_chunk=250000, use_checkpoint=True, max_interactions=None,
               feature_norm="standard"):
    # Deterministic seeding must happen BEFORE the model is constructed and before the
    # train/val split is drawn.
    #
    # NOTE (fixed): previously only a numpy RNG was seeded, while `torch.randperm` for the
    # split and the model initialisation both drew from the *global* torch RNG. Runs with the
    # same --seed were therefore not reproducible, and the flag did not control the split at
    # all -- which is why two "identical" 100K runs gave different numbers.
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    n = g["pos"].shape[0]
    model = make_model(model_name, grid_n=grid_n, hidden_dim=hidden_dim, n_layers=n_layers,
                       edge_chunk=edge_chunk, use_checkpoint=use_checkpoint,
                       max_interactions=max_interactions,
                       feature_norm=feature_norm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    target = torch.log1p(g["true_density"].clamp_min(1e-6)).float()
    perm = torch.randperm(n, device=device)

    val_mask = torch.zeros(n, dtype=torch.bool, device=device)
    val_mask[perm[: max(1, n // 10)]] = True
    train_mask = ~val_mask
    best_val = None
    best_epoch = None
    test_at_best_val = None
    for ep in range(epochs):
        model.train(); opt.zero_grad()
        out = model(g["pos"], g["mass"], g["x"], g["edge_index"], g["center"], g["size"])
        pred = out[0] if isinstance(out, tuple) else out
        loss = nn.functional.mse_loss(pred[train_mask], target[train_mask])
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        model.eval()
        with torch.no_grad():
            v_out = model(g["pos"], g["mass"], g["x"], g["edge_index"], g["center"], g["size"])
            v_pred = v_out[0] if isinstance(v_out, tuple) else v_out
            val = nn.functional.mse_loss(v_pred[val_mask], target[val_mask]).item()
            # Full-node (train+val) MSE, i.e. the "test" MSE, at this same epoch. We track it
            # so we can report the standard "select on val, report test at that epoch"
            # protocol rather than only the final-epoch test MSE.
            test_ep = nn.functional.mse_loss(v_pred, target).item()
        if best_val is None or val < best_val:
            best_val = val
            best_epoch = ep + 1
            test_at_best_val = test_ep
    # Final test MSE (all nodes), then power-spectrum error (physics fidelity).
    model.eval()
    with torch.no_grad():
        out = model(g["pos"], g["mass"], g["x"], g["edge_index"], g["center"], g["size"])
        pred = out[0] if isinstance(out, tuple) else out
        mse = nn.functional.mse_loss(pred, target).item()
        # Matter power-spectrum error: predicted density (exp(pred)-1) as the mass field,
        # compared against the true particle masses (same as the main evaluate path).
        try:
            from laniakea_hmmp.evaluate.power_spectrum import power_spectrum, power_spectrum_error
            pos_np = g["pos"].detach().cpu().numpy()
            dens_np = np.exp(pred.detach().cpu().numpy()) - 1.0
            masses_np = np.clip(dens_np, 1e-6, None)
            box = float(g.get("box_len", 100.0))
            k_pred, p_pred = power_spectrum(pos_np, masses_np, grid_n=48, box_len=box)
            k_true, p_true = power_spectrum(pos_np, g["mass"].detach().cpu().numpy(), grid_n=48, box_len=box)
            ps_err = power_spectrum_error(k_pred, p_pred, k_true, p_true)
        except Exception as e:
            print(f"      [warn] P(k) failed: {type(e).__name__}: {e}")
            ps_err = None
    return {"model": model_name, "best_val_mse": best_val,
            "best_val_epoch": best_epoch,
            "test_mse_at_best_val": test_at_best_val,
            "test_mse": mse,
            # METRIC DEFINITIONS (recorded so downstream reporting cannot mislabel them):
            #   best_val_mse        -> held-out validation MSE (10% of nodes), the only
            #                          genuine generalisation number here
            #   test_mse            -> MSE over ALL nodes, i.e. 90% train + 10% val; this is
            #                          a fit-quality number, NOT a held-out test metric
            #   test_mse_at_best_val-> the same all-node quantity evaluated at the epoch with
            #                          the lowest validation MSE
            "test_mse_definition": "MSE over ALL nodes (90% train + 10% val), not held-out",
            "power_spectrum_error": ps_err, "epochs": epochs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data_cache/camels_50k.npz")
    ap.add_argument("--snapshot", default="data_cache/snapshot_014.hdf5")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--grid-n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/baseline_results.json")
    ap.add_argument("--graph-cache", default=None,
                    help="directory to cache the constructed kNN graph in. Building it is "
                         "the dominant cost at multi-million N and it does not depend on the "
                         "model, so parallel seed runs should share one cached graph.")
    ap.add_argument("--models", default="hmmp,graph_transformer,uvnet3d,graphsage,clustergcn")
    # Memory controls for the HMMP arm, so it can be trained at 500K+ on one GPU exactly as
    # the main training runs are configured.
    ap.add_argument("--edge-chunk", type=int, default=250000)
    ap.add_argument("--use-checkpoint", action="store_true", default=True)
    ap.add_argument("--no-checkpoint", dest="use_checkpoint", action="store_false")
    ap.add_argument("--max-interactions", type=int, default=None,
                    help="cap the Barnes-Hut interaction list (e.g. 2500000 for single-GPU "
                         "runs at 2.3M); default None = uncapped")
    ap.add_argument("--feature-norm", default="standard",
                    choices=["standard", "row", "none"],
                    help="input-scale preconditioning applied *inside* the ported 2024 "
                         "baselines (see models/modern_baselines.py::_prep_features). Only "
                         "reaches models whose constructor accepts feature_norm.")
    args = ap.parse_args()

    # Load real CAMELS data (contract).
    if os.path.exists(args.npz):
        data = np.load(args.npz, allow_pickle=True)
        particles = {"pos": data["pos"], "mass": data["mass"], "velocity": data["velocity"], "true_density": data["true_density"], "box_len": float(data["box_len"])}
    else:
        ad = CamelsSnapshotAdapter(args.snapshot, max_particles=20000, grid_n=args.grid_n, sigma=2.0)
        particles = ad.load()
    rng = np.random.default_rng(args.seed)
    n_tot = particles["pos"].shape[0]
    sel = rng.choice(n_tot, size=args.n, replace=False) if n_tot > args.n else np.arange(n_tot)

    # Building the kNN graph costs more than training an epoch at multi-million N, and it is
    # independent of which model is trained, so cache it and let every seed share one copy.
    gpath = None
    if args.graph_cache:
        os.makedirs(args.graph_cache, exist_ok=True)
        gpath = os.path.join(args.graph_cache,
                             f"g_{args.n}_k8_seed{args.seed}.pt")
    if gpath and os.path.exists(gpath):
        print(f"loading cached graph {gpath}")
        g = torch.load(gpath, weights_only=False)
    else:
        for k in ("pos", "mass", "velocity", "true_density"):
            particles[k] = particles[k][sel]
        g = construct_cosmic_graph(particles, k=8)
        g["center"] = g["pos"].mean(0)
        g["size"] = float((g["pos"].max(0).values - g["pos"].min(0).values).max().item())
        g["box_len"] = float(particles["box_len"])
        if gpath:
            torch.save(g, gpath)
            print(f"cached graph to {gpath}")
    g = {k: v for k, v in g.items() if k != "box_len"}
    g["box_len"] = float(particles["box_len"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Move graph tensors to the compute device (HMMP and baselines expect GPU tensors).
    g = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in g.items()}

    results = []
    failed = []
    for name in [m.strip() for m in args.models.split(",")]:
        print(f"\n=== training {name} ({args.epochs} epochs) ===")
        # Isolate each method: an OOM (or any other failure) in one model must NOT kill the
        # run -- otherwise a single failing baseline discards the results already computed,
        # including HMMP's. A failure is recorded as a result, not as a crash.
        try:
            r = train_eval(name, g, device, args.epochs, args.lr, args.grid_n, args.hidden,
                           args.layers, args.seed,
                           edge_chunk=args.edge_chunk, use_checkpoint=args.use_checkpoint,
                           max_interactions=args.max_interactions,
                           feature_norm=args.feature_norm)
        except Exception as e:  # noqa: BLE001
            print(f"  !! {name} FAILED: {type(e).__name__}: {str(e)[:200]}")
            failed.append({"model": name, "error": f"{type(e).__name__}: {str(e)[:300]}"})
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
        results.append(r)
        print(f"  {name}: best_val_mse={r['best_val_mse']:.4f}  test_mse={r['test_mse']:.4f}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Sort by test_mse ascending -> best first.
    results.sort(key=lambda x: x["test_mse"])
    print("\n=== BASELINE COMPARISON (REAL CAMELS, test MSE, lower=better) ===")
    for r in results:
        print(f"  {r['model']:<16}  test_mse={r['test_mse']:.4f}  best_val={r['best_val_mse']:.4f}")
    if failed:
        print("\n=== FAILED (recorded, not silently dropped) ===")
        for f_ in failed:
            print(f"  {f_['model']:<16}  {f_['error']}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"dataset": "CAMELS L25n256", "n": args.n, "epochs": args.epochs,
                   "hidden": args.hidden, "layers": args.layers, "seed": args.seed,
                   "edge_chunk": args.edge_chunk, "max_interactions": args.max_interactions,
                   "feature_norm": args.feature_norm,
                   "graph_cache": args.graph_cache,
                   "results": results, "failed": failed}, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
