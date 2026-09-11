#!/usr/bin/env python
"""Single-process training-step feasibility probe at large N.

Answers one narrow question: can a given model, at a given configuration, complete a real
optimiser step (forward + backward + clip + step) on this GPU, and what does it peak at?

The motivation is fairness at scale. The headline claim of this work is 2.3M nodes, so the
comparison is only meaningful if the *baselines* were given the same chance to run there.
Earlier, the Graph Transformer OOM'd at 1M purely because it had a hard-coded edge chunk and
no gradient checkpointing while HMMP had both --- an architectural "win" that was really a
configuration difference. This probe is how we check, per model, whether such a difference
still exists at the top scale.

Run one model per process: memory must not leak from one model's check into the next.

    python scripts/probe_training_step.py --model graph_transformer --n 2300000 \
        --hidden 128 --layers 3 --edge-chunk 100000 --out outputs/probe_gt_2m3.json

Outputs JSON with {ok, error, peak_gb, params, seconds, loss}. A failure is a result.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch import nn


def build_model(name: str, grid_n: int, hidden: int, layers: int, edge_chunk: int,
                use_checkpoint: bool, max_interactions: int | None) -> nn.Module:
    from laniakea_hmmp.models.baselines import get_baseline
    from laniakea_hmmp.models.hmmp import HMMP

    if name == "hmmp":
        return HMMP(node_dim=2, hidden_dim=hidden, n_layers=layers, use_quadrupole=False,
                    max_leaf=16, max_depth=20, theta=0.5,
                    edge_chunk=edge_chunk, use_checkpoint=use_checkpoint,
                    max_interactions=max_interactions)
    if name == "uvnet3d":
        return get_baseline(name, grid_n=grid_n)
    # get_baseline filters kwargs by signature, so models without memory controls
    # (GraphSAGE, Cluster-GCN) simply ignore them -- which is itself the finding, if they OOM.
    return get_baseline(name, node_dim=2, hidden_dim=hidden, n_layers=layers,
                        edge_chunk=edge_chunk, use_checkpoint=use_checkpoint)


def load_graph(npz: str, cache_dir: str, n: int, k: int, seed: int, device: torch.device):
    """Build (or reload) the kNN cosmic graph for `n` particles, cached to disk."""
    from laniakea_hmmp.data.graph import construct_cosmic_graph

    os.makedirs(cache_dir, exist_ok=True)
    gpath = os.path.join(cache_dir, f"g_{n}_k{k}_seed{seed}.pt")
    if os.path.exists(gpath):
        print(f"[probe] loading cached graph {gpath}")
        g = torch.load(gpath, weights_only=False)
    else:
        print(f"[probe] building graph (n={n}, k={k}) ...")
        data = np.load(npz, allow_pickle=True)
        n_tot = data["pos"].shape[0]
        rng = np.random.default_rng(seed)
        sel = (rng.choice(n_tot, size=n, replace=False) if n_tot > n
               else np.arange(n_tot))
        particles = {key: data[key][sel]
                     for key in ("pos", "mass", "velocity", "true_density")}
        particles["box_len"] = float(data["box_len"])
        g = construct_cosmic_graph(particles, k=k)
        g["center"] = g["pos"].mean(0)
        g["size"] = float((g["pos"].max(0).values - g["pos"].min(0).values).max().item())
        g["box_len"] = float(particles["box_len"])
        torch.save(g, gpath)
        print(f"[probe] cached graph to {gpath}")
    return {key: (val.to(device) if isinstance(val, torch.Tensor) else val)
            for key, val in g.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--npz", default="/root/autodl-tmp/camels_2M3.npz")
    ap.add_argument("--cache-dir", default="/root/autodl-tmp/graph_cache")
    ap.add_argument("--n", type=int, default=2300000)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--edge-chunk", type=int, default=100000)
    ap.add_argument("--max-interactions", type=int, default=None)
    ap.add_argument("--no-checkpoint", dest="use_checkpoint", action="store_false",
                    default=True)
    ap.add_argument("--grid-n", type=int, default=48)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=1,
                    help="number of optimiser steps; >1 gives a per-step time estimate")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    g = load_graph(args.npz, args.cache_dir, args.n, args.k, args.seed, device)
    n_actual = g["pos"].shape[0]
    target = torch.log1p(g["true_density"].clamp_min(1e-6)).float()
    print(f"[probe] {args.model}: n={n_actual}  edges={g['edge_index'].shape[1]}")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    t0 = time.time()
    ok, err, n_param, last_loss = True, None, None, None

    try:
        model = build_model(args.model, args.grid_n, args.hidden, args.layers,
                            args.edge_chunk, args.use_checkpoint,
                            args.max_interactions).to(device)
        n_param = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        for _ in range(args.steps):
            model.train()
            opt.zero_grad(set_to_none=True)
            out = model(g["pos"], g["mass"], g["x"], g["edge_index"], g["center"], g["size"])
            pred = out[0] if isinstance(out, tuple) else out
            loss = nn.functional.mse_loss(pred, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            last_loss = float(loss.item())
            del loss, pred, out
    except Exception as exc:  # noqa: BLE001 - a failure is a result here
        ok = False
        err = f"{type(exc).__name__}: {str(exc)[:400]}"

    elapsed = time.time() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 2 ** 30
    result = {
        "model": args.model,
        "ok": ok,
        "error": err,
        "n": n_actual,
        "edges": int(g["edge_index"].shape[1]),
        "hidden": args.hidden,
        "layers": args.layers,
        "edge_chunk": args.edge_chunk,
        "use_checkpoint": args.use_checkpoint,
        "max_interactions": args.max_interactions,
        "steps": args.steps,
        "params": n_param,
        "loss": last_loss,
        "peak_gb": peak_gb,
        "seconds": elapsed,
        "seconds_per_step": elapsed / args.steps,
        "gpu": torch.cuda.get_device_name(0),
    }
    print(json.dumps(result, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(result, fh, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
