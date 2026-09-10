#!/usr/bin/env python
"""Peak-GPU-memory scaling comparison: HMMP vs Graph Transformer vs GraphSAGE.

Measures ``torch.cuda.max_memory_allocated`` for a single forward pass at several
node counts (10K / 50K / 100K / 200K), showing HMMP's sparse Barnes-Hut interaction
list scales as O(N log N) in memory while a full graph Transformer scales as O(N^2).

Usage (A800):
    python scripts/benchmark_memory.py --npz data_cache/camels_2M3.npz \
        --scales 10000,50000,100000 --out outputs/memory_compare.json
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from laniakea_hmmp.data.camels import CamelsSnapshotAdapter
from laniakea_hmmp.data.graph import construct_cosmic_graph
from laniakea_hmmp.models.baselines import get_baseline
from laniakea_hmmp.models.hmmp import HMMP


def sample(particles, n, seed=0):
    rng = np.random.default_rng(seed)
    if particles["pos"].shape[0] > n:
        sel = rng.choice(particles["pos"].shape[0], size=n, replace=False)
        out = {k: v[sel] for k, v in particles.items() if isinstance(v, np.ndarray)}
        out["box_len"] = particles["box_len"]
        return out
    return particles


def measure(model, g, device, edge_chunk):
    model = model.to(device)
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        out = model(g["pos"].to(device), g["mass"].to(device), g["x"].to(device),
                    g["edge_index"].to(device), g["center"].to(device), g["size"])
        _ = out[0] if isinstance(out, tuple) else out
    peak = torch.cuda.max_memory_allocated()
    return peak


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default="data_cache/camels_2M3.npz")
    ap.add_argument("--scales", default="10000,50000,100000")
    ap.add_argument("--models", default="hmmp,graph_transformer,graphsage,clustergcn")
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--edge-chunk", type=int, default=500000)
    ap.add_argument("--max-interactions", type=int, default=None,
                    help="cap the Barnes-Hut interaction list (as the single-GPU training "
                         "runs do); default None = uncapped. At 2.3M the uncapped list has "
                         "~136M entries and may not fit on one 80 GB GPU.")
    ap.add_argument("--out", default="outputs/memory_compare.json")
    args = ap.parse_args()

    data = np.load(args.npz, allow_pickle=True)
    particles = {"pos": data["pos"], "mass": data["mass"], "velocity": data["velocity"],
                 "true_density": data["true_density"], "box_len": float(data["box_len"])}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scales = [int(s) for s in args.scales.split(",")]
    models = [m.strip() for m in args.models.split(",")]

    results = {}
    for n in scales:
        p = sample(particles, n)
        g = construct_cosmic_graph(p, k=12)
        g["center"] = g["pos"].mean(0)
        g["size"] = float((g["pos"].max(0).values - g["pos"].min(0).values).max().item())
        g["box_len"] = float(p["box_len"])
        results[n] = {}
        for name in models:
            if name == "hmmp":
                model = HMMP(node_dim=2, hidden_dim=args.hidden, n_layers=3,
                             use_quadrupole=False, edge_chunk=args.edge_chunk,
                             use_checkpoint=True, max_interactions=args.max_interactions)
            else:
                model = get_baseline(name, node_dim=2, hidden_dim=args.hidden,
                                     n_layers=3, grid_n=32)
            try:
                if device.type == "cuda":
                    peak = measure(model, g, device, args.edge_chunk)
                else:
                    peak = float("nan")  # memory only measurable on GPU
                results[n][name] = peak
                print(f"N={n:<7} {name:<18} peak={peak/1e9:.3f} GB")
            except Exception as e:
                print(f"N={n:<7} {name:<18} FAILED {type(e).__name__}: {e}")
                results[n][name] = None

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"dataset": "CAMELS", "models": models, "scales": [str(s) for s in scales],
                   "hidden": args.hidden, "max_interactions": args.max_interactions,
                   "edge_chunk": args.edge_chunk,
                   "peak_mb_by_model": {str(n): {m: (v / 1e6 if v else None) for m, v in r.items()} for n, r in results.items()}},
                  fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
