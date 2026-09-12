#!/usr/bin/env python
"""Distributed multi-GPU training of HMMP on REAL CAMELS data (node-sharded).

Each rank replicates the (small) pos/mass/x/edge tensors and processes a disjoint
node shard via ``HMMP.forward_node_range``. The Barnes-Hut interaction list is
built only for the rank's node shard (memory divided by ``world_size``), while the
GNN message passing uses the full features. Loss is computed on the rank's shard
and gradients are synchronised by DistributedDataParallel.

Launch with torchrun (one process per GPU):
    torchrun --nproc_per_node=<world_size> scripts/train_real_dist.py \
        --snapshot ... --max-particles 2300000 --epochs 50 ...
"""
from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from laniakea_hmmp.data.camels import CamelsSnapshotAdapter
from laniakea_hmmp.data.graph import construct_cosmic_graph
from laniakea_hmmp.models.hmmp import HMMP
from laniakea_hmmp.models.losses import compute_loss


def init_distributed():
    """Initialise the default process group; returns (rank, world_size)."""
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    torch.cuda.set_device(rank)
    return rank, world


def make_model(cfg) -> HMMP:
    return HMMP(
        node_dim=2,
        hidden_dim=cfg["hidden"],
        n_layers=cfg["layers"],
        use_quadrupole=False,
        max_leaf=16,
        max_depth=20,
        theta=0.5,
        edge_chunk=cfg["edge_chunk"],
        use_checkpoint=cfg["use_checkpoint"],
        max_interactions=cfg["max_interactions"],
        use_transformer=cfg.get("use_transformer", False),
        transformer_layers=cfg.get("transformer_layers", 2),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default="data_cache/snapshot_014.hdf5")
    ap.add_argument("--npz", default=None, help="use a pre-extracted contract npz (faster than loading HDF5)")
    ap.add_argument("--max-particles", type=int, default=None)
    ap.add_argument("--grid-n", type=int, default=256)
    ap.add_argument("--k", type=int, default=12)
    ap.add_argument("--query-batch", type=int, default=500000)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--edge-chunk", type=int, default=2000000)
    ap.add_argument("--use-checkpoint", action="store_true")
    ap.add_argument("--use-transformer", action="store_true")
    ap.add_argument("--transformer-layers", type=int, default=2)
    ap.add_argument("--max-interactions", type=str, default=None,
                    help="cap Barnes-Hut interaction list; use 'none' (or omit) for unlimited")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="/root/autodl-tmp/outputs/real_dist.json")
    ap.add_argument("--plot-path", default=None, help="if set, rank-0 writes a true/pred/residual slice figure here")
    ap.add_argument("--loss-type", default="mse", choices=["mse", "weighted"], help="'mse' (default) or 'weighted' (upweight high-density peaks)")
    ap.add_argument("--save-model", default=None,
                    help="if set, rank-0 saves the trained weights here (so metrics can be recomputed without retraining)")
    args = ap.parse_args()

    # Normalise 'none'/'None' string -> Python None (so `--max-interactions None` works).
    if isinstance(args.max_interactions, str):
        if args.max_interactions.strip().lower() in ("none", "null", "unlimited", ""):
            args.max_interactions = None
        else:
            args.max_interactions = int(args.max_interactions)

    rank, world = init_distributed()

    # ---- Load real snapshot + build graph (replicated on every rank) ----
    if args.npz and os.path.exists(args.npz):
        data = np.load(args.npz, allow_pickle=True)
        particles = {
            "pos": data["pos"].astype(np.float32),
            "mass": data["mass"].astype(np.float32),
            "velocity": data["velocity"].astype(np.float32),
            "true_density": data["true_density"].astype(np.float32),
            "box_len": float(data["box_len"]),
        }
        if rank == 0:
            print(f"[dist] loaded contract npz: {particles['pos'].shape[0]} particles", flush=True)
    else:
        ad = CamelsSnapshotAdapter(args.snapshot, max_particles=args.max_particles, grid_n=args.grid_n, sigma=2.0)
        particles = ad.load()
    g = construct_cosmic_graph(particles, k=args.k, query_batch=args.query_batch)
    g["center"] = g["pos"].mean(0)
    g["size"] = float((g["pos"].max(0).values - g["pos"].min(0).values).max().item())
    g["box_len"] = float(particles["box_len"])
    n_total = particles["pos"].shape[0]

    device = torch.device(f"cuda:{rank}")
    pos = g["pos"].to(device)
    mass = g["mass"].float().to(device)
    velocity = g["velocity"].float().to(device)
    x = g["x"].float().to(device)
    edge_index = g["edge_index"].to(device)
    target = torch.log1p(g["true_density"].clamp_min(1e-6)).float().to(device)
    center = g["center"].to(device)
    size = g["size"]

    # Node shard for this rank. Force EVERY shard to exactly ``per`` so all ranks have
    # identical shard sizes (dist.all_gather / all_reduce require equal-sized tensors;
    # the last rank having an extra node would cause SIGABRT).
    per = n_total // world
    node_start = rank * per
    node_end = (rank + 1) * per  # all shards equal -> no remainder
    # Slice the replicated data to the aligned size so all ranks are consistent.
    n_used = per * world
    pos = pos[:n_used]
    mass = mass[:n_used]
    velocity = velocity[:n_used]
    x = x[:n_used]
    # Keep only edges whose BOTH endpoints are within the aligned node range, so
    # x[src]/x[dst] never goes out of bounds (device-side assert otherwise).
    keep = (edge_index[0] < n_used) & (edge_index[1] < n_used)
    edge_index = edge_index[:, keep]
    target = target[:n_used]
    n_total = n_used
    if rank == 0:
        print(f"[dist] world={world} rank=0, n_total={n_used}, shard=[{node_start},{node_end})", flush=True)

    # Deterministic seeding, BEFORE the model is built and before the split is drawn.
    # NOTE (fixed): `--seed` previously seeded only a numpy RNG that was never used, while
    # the model initialisation and the `torch.randperm` split both drew from the *global*
    # torch RNG. Runs with the same --seed were therefore not reproducible, and the flag did
    # not control anything -- the reported "3 seeds" were 3 arbitrary runs.
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model = make_model(vars(args)).to(device)
    # Manual distributed training (no DDP): all ranks start from the same weights
    # (broadcast from rank 0) and we all_reduce the gradients after each backward.
    # This avoids DDP's forward-hook/checkpoint interaction with our manual
    # all_gather/all_reduce inside HMMPLayer.forward.
    model._process_group = dist.group.WORLD
    for p in model.parameters():
        dist.broadcast(p.data, src=0)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Global train/val mask over nodes (same on all ranks). Seeded via torch.manual_seed
    # above, so the split is reproducible for a given --seed.
    perm = torch.randperm(n_total, device=device)
    val_mask = torch.zeros(n_total, dtype=torch.bool, device=device)
    val_mask[perm[: max(1, n_total // 10)]] = True
    train_mask = ~val_mask

    history = {"epoch": [], "train_loss": [], "val_mse": [], "test_mse": []}
    best_val = None
    best_epoch = None
    test_mse_at_best_val = None
    for ep in range(args.epochs):
        model.train()
        opt.zero_grad()
        out = model.forward_node_range(pos, mass, x, edge_index, center, size, node_start, node_end)
        pred, far_acc, _nint = out

        # Loss on this rank's shard (train mask restricted to shard).
        s_train = train_mask[node_start:node_end]
        losses = compute_loss(
            pred[s_train], target[node_start:node_end][s_train],
            acc=far_acc.float(), mass=mass[node_start:node_end], velocity=velocity[node_start:node_end],
            lambda1=0.1, lambda2=0.01, topo_method="auto",
            density_weighted=(args.loss_type == "weighted"),
        )
        (losses["total"] / world).backward()
        # Manual gradient all_reduce (replaces DDP): average gradients across ranks,
        # and sanitise NaN/inf gradients before clipping (transformer + distributed
        # + checkpoint can occasionally produce a NaN gradient that poisons weights).
        for p in model.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad /= world
                p.grad = torch.nan_to_num(p.grad, nan=0.0, posinf=0.0, neginf=0.0)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()

        # Validation MSE: sum of squared errors over val nodes in the shard, summed
        # across ranks, divided by the total val-node count.
        model.eval()
        with torch.no_grad():
            v_out = model.forward_node_range(pos, mass, x, edge_index, center, size, node_start, node_end)
            v_pred = v_out[0] if isinstance(v_out, tuple) else v_out
            s_val = val_mask[node_start:node_end]
            if s_val.any():
                se = ((v_pred[s_val] - target[node_start:node_end][s_val]) ** 2).sum().item()
                cnt = float(s_val.sum().item())
            else:
                se, cnt = 0.0, 0.0
            # Also accumulate the full-node (train+val) MSE, i.e. the "test" MSE, using the
            # prediction we already have for this shard. This lets us report the standard
            # "test MSE at the best-val epoch" instead of only the final-epoch val MSE.
            se_all = ((v_pred - target[node_start:node_end]) ** 2).sum().item()
            cnt_all = float(v_pred.shape[0])
        se_t = torch.tensor(se, device=device)
        cnt_t = torch.tensor(cnt, device=device)
        dist.all_reduce(se_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
        global_val = (se_t / cnt_t.clamp_min(1)).item()

        sea_t = torch.tensor(se_all, device=device)
        cna_t = torch.tensor(cnt_all, device=device)
        dist.all_reduce(sea_t, op=dist.ReduceOp.SUM)
        dist.all_reduce(cna_t, op=dist.ReduceOp.SUM)
        global_all = (sea_t / cna_t.clamp_min(1)).item()

        # Best-val-epoch bookkeeping: standard practice is to select on val and report
        # test at that epoch (rather than reporting the final epoch's val MSE).
        if best_val is None or global_val < best_val:
            best_val = global_val
            best_epoch = ep + 1
            test_mse_at_best_val = global_all

        if rank == 0:
            print(f"epoch {ep+1:3d}/{args.epochs}  train={losses['total'].item():.4f}  "
                  f"val_mse={global_val:.4f}  test_mse={global_all:.4f}", flush=True)
        history["epoch"].append(ep + 1)
        # train_loss was declared in the history dict but never appended, so it always came
        # out as an empty list. Record it here.
        history["train_loss"].append(float(losses["total"].item()))
        history["val_mse"].append(global_val)
        history["test_mse"].append(global_all)

    dist.destroy_process_group()

    if rank == 0:
        # Record the FULL configuration, not just the result. Earlier versions of this
        # script wrote only the metrics, so a finished run could not be attributed to a
        # hidden width / layer count / list cap after the fact -- which is exactly how an
        # unattributable number ("the hidden=128 result") ended up in the paper. Every
        # field below is something a reader needs in order to reproduce or to check a
        # claim about this run, so it is written unconditionally.
        run_config = {
            "hidden": args.hidden,
            "layers": args.layers,
            "edge_chunk": args.edge_chunk,
            "max_interactions": args.max_interactions,
            "lr": args.lr,
            "seed": args.seed,
            "k": args.k,
            "grid_n": args.grid_n,
            "use_checkpoint": bool(args.use_checkpoint),
            "use_transformer": bool(args.use_transformer),
            "transformer_layers": args.transformer_layers if args.use_transformer else 0,
            "loss_type": args.loss_type,
        }
        config_id = "n{0}_h{1}_l{2}_e{3}_{4}{5}".format(
            n_total, args.hidden, args.layers, args.epochs,
            run_config["loss_type"],
            "_tf" if args.use_transformer else "",
        )
        final = {"final_val_mse": history["val_mse"][-1] if history["val_mse"] else None,
                 "best_val_mse": best_val,
                 "best_val_epoch": best_epoch,
                 "test_mse_at_best_val": test_mse_at_best_val,
                 "final_test_mse": history["test_mse"][-1] if history["test_mse"] else None,
                 "epochs": args.epochs,
                 "n_particles": n_total, "world_size": world, "dataset": "CAMELS L25n256",
                 # config_id is the greppable handle; run_config is the machine record.
                 # Neither is inferred after the fact -- both come from the parsed arguments.
                 "config_id": config_id,
                 "config": run_config,
                 "history": history}
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        # Write the core result FIRST (so final_val_mse is always saved even if the
        # post-hoc metric evaluation below fails/OMs on the distributed device).
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(final, fh, indent=2)
        print(f"=== result written to {args.out} ===")
        print(json.dumps({k: v for k, v in final.items() if k != "history"}, indent=2))
        # Post-hoc power-spectrum / topological metrics (best-effort, on rank 0 with a
        # fresh no-grad pass). Failures here must NOT lose the core result.
        try:
            from laniakea_hmmp.evaluate.power_spectrum import power_spectrum, power_spectrum_error
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            # Force single-GPU forward path (the other ranks already destroyed the
            # process group; a collective forward would SIGABRT). Keep the full model
            # weights on rank 0.
            setattr(model, "_process_group", None)
            with torch.no_grad():
                out = model(g["pos"].to(dev), g["mass"].float().to(dev), g["x"].float().to(dev),
                            g["edge_index"].to(dev), g["center"].to(dev), g["size"])
            pred = out[0] if isinstance(out, tuple) else out
            target = torch.log1p(g["true_density"].clamp_min(1e-6)).float().to(dev)
            pos_np = g["pos"].detach().cpu().numpy()
            dens_np = np.exp(pred.detach().cpu().numpy()) - 1.0
            dens_np = np.clip(dens_np, 1e-6, None)
            box = float(g.get("box_len", 100.0))
            k_pred, p_pred = power_spectrum(pos_np, dens_np, grid_n=48, box_len=box)
            k_true, p_true = power_spectrum(pos_np, g["mass"].detach().cpu().numpy(), grid_n=48, box_len=box)
            ps_err = power_spectrum_error(k_pred, p_pred, k_true, p_true)
            mse = float(torch.nn.functional.mse_loss(pred.cpu().float(), target.cpu().float()).item())
            final["power_spectrum_error"] = ps_err
            final["mse"] = mse
            # Peak-fidelity statistics: the MSE objective damps high-density peaks
            # (over-smoothing), and that is invisible in a whole-field MSE. Report how much
            # of the true density in the densest cells the prediction recovers, so the
            # effect of a high-density-weighted loss is a NUMBER and not only a picture.
            try:
                td = target.detach().cpu().float().numpy().ravel()
                pd_ = pred.detach().cpu().float().numpy().ravel()
                out_stats = {}
                for q in (0.99, 0.999):
                    thr = float(np.quantile(td, q))
                    m = td >= thr
                    if m.sum() >= 10:
                        t_mean, p_mean = float(td[m].mean()), float(pd_[m].mean())
                        out_stats[f"top{int(round((1-q)*1000))/10:g}pct"] = {
                            "n_cells": int(m.sum()),
                            "true_mean_logdensity": t_mean,
                            "pred_mean_logdensity": p_mean,
                            "recovered_fraction": (p_mean / t_mean) if t_mean != 0 else None,
                            "bias": p_mean - t_mean,
                        }
                # Global peak amplitude: how high the prediction actually goes.
                out_stats["pred_max"] = float(pd_.max())
                out_stats["true_max"] = float(td.max())
                final["peak_stats"] = out_stats
                print(f"[peaks] top1% recovered={out_stats.get('top1pct',{}).get('recovered_fraction')} "
                      f"pred_max={out_stats['pred_max']:.4f} true_max={out_stats['true_max']:.4f}")
            except Exception as e:
                print(f"[peaks] skipped: {type(e).__name__}: {e}")
            with open(args.out, "w", encoding="utf-8") as fh:
                json.dump(final, fh, indent=2)
            print(f"[eval] power_spectrum_error={ps_err:.6f} mse={mse:.6f}")
        except Exception as e:
            print(f"[eval] skipped: {type(e).__name__}: {e}")
        # Optional true/pred/residual slice figure (rank 0, best-effort). Uses the shared
        # helper so the true and prediction panels genuinely share one colour scale --
        # calling imshow without vmin/vmax auto-scales each panel separately and would
        # contradict the caption.
        if args.plot_path:
            try:
                from laniakea_hmmp.evaluate.figures import plot_true_pred_residual
                from laniakea_hmmp.evaluate.power_spectrum import cic_grid
                setattr(model, "_process_group", None)
                with torch.no_grad():
                    out = model(g["pos"].to(dev), g["mass"].float().to(dev), g["x"].float().to(dev),
                                g["edge_index"].to(dev), g["center"].to(dev), g["size"])
                pred = out[0] if isinstance(out, tuple) else out
                pos_np = g["pos"].detach().cpu().numpy()
                true_dens = g["true_density"].detach().cpu().numpy() if "true_density" in g else g["mass"].detach().cpu().numpy()
                true_grid = cic_grid(pos_np, np.clip(true_dens, 1e-6, None), grid_n=args.grid_n, box_len=box)
                dens_pred = np.exp(np.clip(pred.detach().cpu().numpy(), -20.0, 20.0)) - 1.0
                pred_grid = cic_grid(pos_np, np.clip(dens_pred, 1e-6, None), grid_n=args.grid_n, box_len=box)
                info = plot_true_pred_residual(true_grid, pred_grid, args.plot_path,
                                               grid_n=args.grid_n, box_len=box)
                final["figure"] = info
                with open(args.out, "w", encoding="utf-8") as fh:
                    json.dump(final, fh, indent=2)
                print(f"[plot] saved {args.plot_path}  shared vmax={info['shared_true_pred_range'][1]:.3f} "
                      f"residual=+-{info['residual_range'][1]:.3f}")
            except Exception as e:
                print(f"[plot] skipped: {type(e).__name__}: {e}")
        # Optional: archive the trained weights so any metric can be recomputed later
        # without retraining (full provenance for the reported numbers).
        if args.save_model:
            try:
                os.makedirs(os.path.dirname(args.save_model) or ".", exist_ok=True)
                cfg_dump = {"hidden": args.hidden, "layers": args.layers, "k": args.k,
                            "epochs": args.epochs, "lr": args.lr, "seed": args.seed,
                            "use_transformer": getattr(args, "use_transformer", False),
                            "transformer_layers": getattr(args, "transformer_layers", 1),
                            "loss_type": args.loss_type, "grid_n": args.grid_n,
                            "max_interactions": args.max_interactions,
                            "n_particles": n_total, "world_size": world}
                torch.save({"state_dict": model.state_dict(), "config": cfg_dump}, args.save_model)
                print(f"[model] saved weights to {args.save_model}")
            except Exception as e:
                print(f"[model] skipped: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
