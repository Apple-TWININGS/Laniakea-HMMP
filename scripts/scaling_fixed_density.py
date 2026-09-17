#!/usr/bin/env python
"""Fixed-density (self-similar) scaling ladder -- the re-run `docs/CHECKS.md` item 3 asks for.

The default scaling harness (`scripts/scaling.py`) generates every cloud at a fixed
``box_len=100`` with ``grid_n=32``, so the particle density rises with ``N`` and the
admitted far-interaction count grows faster than ``O(N log N)``. That makes the
measured growth a property of the benchmark family, and it is why the manuscript
currently quotes no complexity class.

This script re-measures the same two curves on a **self-similar** family: the linear
size and the grid scale together, so particles per unit volume -- and the clustering
in units of the grid -- are held fixed while ``N`` grows by ``L**3``:

    L   grid_n   box_len        N
    1       32       100     1,000
    2       64       200     8,000
    4      128       400    64,000
    8      256       800   512,000

A self-similar Barnes-Hut family should show the interaction list per particle growing
like ``log N``, hence total work like ``N log N``. If it does not, the honest reading
is that the operator is not ``O(N log N)`` on this class of input either, and the
limitation stands.

Usage:
    python scripts/scaling_fixed_density.py --out outputs/scaling_fixed_density.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from laniakea_hmmp.data.graph import construct_cosmic_graph  # noqa: E402
from laniakea_hmmp.data.synthetic import generate_particle_cloud  # noqa: E402
from laniakea_hmmp.evaluate.scaling import time_forward  # noqa: E402
from laniakea_hmmp.models.barnes_hut import BarnesHutTree  # noqa: E402
from laniakea_hmmp.train.trainer import TrainConfig, _make_model  # noqa: E402

RUNGS = (1, 2, 4, 8)
BASE_N, BASE_GRID, BASE_BOX = 1000, 32, 100.0
THETA = 0.5
BASE_LEAF, BASE_DEPTH = 8, 20


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default="outputs/scaling_fixed_density.json")
    ap.add_argument("--theta", type=float, default=THETA)
    ap.add_argument("--query", type=int, default=2048,
                    help="query nodes sampled for the interaction-count column")
    ap.add_argument("--rungs", default=",".join(str(v) for v in RUNGS),
                    help="linear-size multipliers to run, e.g. 1,2 (N = 1000*L^3)")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    rungs = [int(v) for v in args.rungs.split(",") if v.strip()]
    print(f"[fdscaling] device={device}  theta={args.theta}  rungs={rungs}")

    rows = []
    for L in rungs:
        n = BASE_N * L ** 3
        grid_n = BASE_GRID * L
        box_len = BASE_BOX * L
        density = n / box_len ** 3

        parts = generate_particle_cloud(n_particles=n, grid_n=grid_n, box_len=box_len, seed=0)
        graph = construct_cosmic_graph(parts, k=8)
        data = {k: v.to(device) for k, v in graph.items() if isinstance(v, torch.Tensor)}

        model = _make_model(TrainConfig(model="hmmp", n_particles=n, epochs=1))
        t = time_forward(model, data, device, repeats=args.repeats)

        # Deterministic interaction-count column, at the same opening angle and leaf size
        # the operator uses. Sampled query nodes: the count per query node is the quantity
        # that has to stay flat (up to log N) if the method is O(N log N).
        pos = data["pos"].detach().float().cpu()
        mass = data["mass"].detach().float().cpu()
        center = pos.mean(0).detach()
        size = float((pos.max(0).values - pos.min(0).values).max().item()) * 1.05
        tree = BarnesHutTree(pos, center=center, size=size, max_leaf=BASE_LEAF, max_depth=BASE_DEPTH)
        rng = np.random.default_rng(0)
        q = torch.from_numpy(np.sort(rng.choice(n, size=min(args.query, n), replace=False)))
        t0 = time.perf_counter()
        fs, _fc, ns, nc = tree.build_interaction_list(theta=args.theta,
                                                      device=torch.device("cpu"), query_nodes=q)
        _owner, _pid, mask = tree.expand_leaf_particles(nc.numpy(), self_particles=ns.numpy())
        build_s = time.perf_counter() - t0
        far_per_q = float(fs.numel()) / q.numel()
        near_per_q = float(mask.sum()) / q.numel()

        rows.append({
            "L": L, "n": n, "grid_n": grid_n, "box_len": box_len,
            "density": density,
            "hmmp_time_s": float(t),
            "far_terms_per_query": far_per_q,
            "near_terms_per_query": near_per_q,
            "terms_per_query": far_per_q + near_per_q,
            "list_build_s": build_s,
        })
        print(f"[fdscaling] L={L} n={n:>7} grid={grid_n:>4} box={box_len:>6.0f} "
              f"t={t:8.4f}s  far/q={far_per_q:9.1f}  near/q={near_per_q:9.1f}  "
              f"terms/q={far_per_q + near_per_q:9.1f}")

    n0 = rows[0]["n"]
    n1 = rows[-1]["n"]
    grow = n1 / n0
    ref = {
        "n_growth": grow,
        "O(N)": grow,
        "O(N_logN)": grow * (np.log(n1) / np.log(n0)),
        "O(N^2)": grow ** 2,
    }
    times = np.array([r["hmmp_time_s"] for r in rows])
    tips = np.array([r["terms_per_query"] for r in rows])
    print(f"[fdscaling] size growth {grow:.0f}x  time growth {times[-1] / times[0]:.3f}  "
          f"terms/query growth {tips[-1] / tips[0]:.3f}")
    print(f"[fdscaling] references: O(N)={ref['O(N)']:.3f}  "
          f"O(NlogN)={ref['O(N_logN)']:.3f}  O(N^2)={ref['O(N^2)']:.0f}")

    out = {
        "family": "self-similar (L, grid_n and box_len scale together; density fixed)",
        "theta": args.theta, "max_leaf": BASE_LEAF, "max_depth": BASE_DEPTH,
        "query_nodes": args.query, "device": str(device),
        "rows": rows,
        "growth": {
            "time": float(times[-1] / times[0]),
            "terms_per_query": float(tips[-1] / tips[0]),
            "n": float(grow),
            "reference_O_N": float(ref["O(N)"]),
            "reference_O_NlogN": float(ref["O(N_logN)"]),
            "reference_O_N2": float(ref["O(N^2)"]),
        },
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"[fdscaling] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
