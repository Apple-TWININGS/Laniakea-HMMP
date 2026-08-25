#!/usr/bin/env python
"""Measure scaling and error-vs-order curves; writes JSON for the figure scripts.

Usage:
    python scripts/scaling.py --out outputs/scaling.json
"""

from __future__ import annotations

import argparse
import json
import os

import torch

from laniakea_hmmp.evaluate.scaling import measure_error_vs_order, measure_scaling
from laniakea_hmmp.train.trainer import TrainConfig, _make_model
from laniakea_hmmp.data.synthetic import generate_particle_cloud
from laniakea_hmmp.data.graph import construct_cosmic_graph


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="outputs/scaling.json")
    ap.add_argument("--max-n", type=int, default=20000)
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    sizes = [1000, 3000, 10000, 20000]

    def make_data(n: int):
        parts = generate_particle_cloud(n_particles=n, grid_n=32, seed=0)
        g = construct_cosmic_graph(parts, k=8)
        g["center"] = g["pos"].mean(0).detach()
        g["size"] = float((g["pos"].max(0).values - g["pos"].min(0).values).max().item())
        return {k: v.to(device) for k, v in g.items() if k != "box_len"}

    def make_model():
        cfg = TrainConfig(model="hmmp", n_particles=1000, epochs=1)
        return _make_model(cfg)

    print(f"[scaling] device={device}")
    scaling = measure_scaling(sizes, make_model, make_data, device, repeats=2)
    assert callable(make_model) and callable(make_data)
    order_data = measure_error_vs_order(n_points=1000, seed=0, device=device)

    out = {
        "scaling": {k: v.tolist() for k, v in scaling.items()},
        "error_vs_order": {k: v.tolist() for k, v in order_data.items()},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"[scaling] wrote {args.out}")
    print("[scaling] sizes:", scaling["n"].tolist())
    print("[scaling] hmmp_time:", [f"{t:.3f}" for t in scaling["hmmp_time"]])
    print("[scaling] exact_time:", [f"{t:.3f}" for t in scaling["exact_time"]])
    print("[scaling] rel_err by order:", [f"{x:.4f}" for x in order_data["rel_err"]])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
