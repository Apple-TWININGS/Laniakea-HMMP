#!/usr/bin/env python
"""Measure what defect D8 costs, by running the fixed and pre-fix trees on one machine.

Why this exists
---------------
The manuscript's cost tables were measured *before* defect D8 was fixed, and D8 changes the octree:
the root is now the bounding box rather than the caller's positional mean, and octant centres are
now ``size/4`` from their parent rather than ``size/2`` (``legacy_geometry``, ``barnes_hut.py``
lines 122-130 and 191). A different tree admits a different number of far interactions, so both the
forward-pass time and the peak interaction-list memory move. Neither committed artifact
(``outputs/scaling.json``, ``outputs/memory_hmmp_2M3_*.json``) carries a post-D8 marker.

Re-running the pre-D8 numbers elsewhere cannot separate "the machine changed" from "the tree
changed". This script separates them: it builds the *same* synthetic cloud, the *same* model
configuration, and times the forward pass twice, toggling only ``legacy_geometry``. The ratio of the
two arms is the cost of the fix on this machine; the ratio *within* an arm across N is what the
O(N log N) claim rests on.

It also counts the far interactions each arm admits, which is the mechanism: if the counts differ,
the timings must too, and the size of that difference is the answer.

Usage:
    python scripts/compare_d8_cost_ab.py [--out outputs/d8_cost_ab.json] [--repeats 3]
"""
from __future__ import annotations

import argparse
import json
import math
import os

import torch

from laniakea_hmmp.data.graph import construct_cosmic_graph
from laniakea_hmmp.data.synthetic import generate_particle_cloud
from laniakea_hmmp.evaluate.scaling import time_forward
from laniakea_hmmp.models.barnes_hut import BarnesHutTree
from laniakea_hmmp.train.trainer import TrainConfig, _make_model

SIZES = [1000, 3000, 10000, 20000]


def make_data(n: int, device: torch.device):
    parts = generate_particle_cloud(n_particles=n, grid_n=32, seed=0)
    g = construct_cosmic_graph(parts, k=8)
    return {k: v.to(device) for k, v in g.items() if isinstance(v, torch.Tensor)}


def make_model(legacy: bool):
    """Build the model exactly as scripts/scaling.py does, then toggle only the tree geometry.

    Going through ``_make_model`` rather than constructing ``HMMP`` by hand keeps this arm-by-arm
    identical to the configuration the published numbers came from; the flag is the only difference.
    """
    cfg = TrainConfig(model="hmmp", n_particles=1000, epochs=1)
    m = _make_model(cfg)
    m.legacy_geometry = bool(legacy)
    return m


def interaction_counts(model, data, device) -> dict:
    """Far and near interaction counts admitted by this arm's tree at theta as configured."""
    pos = data["pos"].to(device)
    center = pos.mean(0).detach()
    size = float((pos.max(0).values - pos.min(0).values).max().item()) * 1.05
    tree = BarnesHutTree(
        pos,
        center=center,
        size=size,
        max_leaf=model.max_leaf,
        max_depth=model.max_depth,
        legacy_geometry=model.legacy_geometry,
    )
    far_src, far_cell, near_src, near_leaf_cell = tree.build_interaction_list(
        theta=model.theta, device=device, max_interactions=model.max_interactions
    )
    return {
        "far": int(far_src.numel()),
        "near": int(near_src.numel()),
        "near_leaf_cell": int(near_leaf_cell.numel()),
        "cells": int(len(tree.cell_center)),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/d8_cost_ab.json")
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[d8ab] device={device}  torch_threads={torch.get_num_threads()}  repeats={args.repeats}")

    rows = []
    for n in SIZES:
        data = make_data(n, device)
        fixed, legacy = make_model(False), make_model(True)
        t_fixed = time_forward(fixed, data, device, repeats=args.repeats)
        t_legacy = time_forward(legacy, data, device, repeats=args.repeats)
        c_fixed = interaction_counts(fixed, data, device)
        c_legacy = interaction_counts(legacy, data, device)
        rows.append(
            {
                "n": n,
                "t_fixed": t_fixed,
                "t_legacy": t_legacy,
                "slowdown": t_fixed / t_legacy if t_legacy else None,
                "counts_fixed": c_fixed,
                "counts_legacy": c_legacy,
                "far_ratio": c_fixed["far"] / c_legacy["far"] if c_legacy["far"] else None,
            }
        )
        print(
            f"[d8ab] N={n:>6}  fixed={t_fixed:.4f}s  legacy={t_legacy:.4f}s  "
            f"fixed/legacy={rows[-1]['slowdown']:.3f}  "
            f"far {c_fixed['far']} vs {c_legacy['far']} ({rows[-1]['far_ratio']:.3f}x)"
        )

    def ratio(key: str) -> float:
        return rows[-1][key] / rows[0][key]

    out = {
        "device": str(device),
        "torch_threads": torch.get_num_threads(),
        "repeats": args.repeats,
        "sizes": SIZES,
        "rows": rows,
        "ratio_within_arm": {
            "fixed": ratio("t_fixed"),
            "legacy": ratio("t_legacy"),
        },
        "o_n_reference": SIZES[-1] / SIZES[0],
        "o_nlogn_reference": (SIZES[-1] * math.log(SIZES[-1]))
        / (SIZES[0] * math.log(SIZES[0])),
        "note": (
            "fixed = corrected geometry (default); legacy = defect D8 reproduced via "
            "BarnesHutTree(legacy_geometry=True). Same machine, same cloud, same model config. "
            "ratio_within_arm is the quantity the O(N log N) claim rests on; ratio across arms is "
            "the cost of the fix on this machine."
        ),
        "counts_are_deterministic": (
            "The interaction counts (far / near / cells) are a deterministic function of the cloud "
            "and the geometry: re-running gives identical values. The far-interaction ratio is the "
            "reportable quantity."
        ),
        "timing_caveat": (
            "THE TIMING COLUMNS ARE NOT SAFE TO QUOTE unless this run was made on an idle machine. "
            "On the 2026-09-17 run the host was a 16-core laptop at 64% background load (browser, "
            "messenger, a node process); two runs of the SAME post-D8 configuration gave "
            "within-arm ratios of 26.7x (scripts/scaling.py) and 77.0x (this script), a factor of "
            "2.9. A wall-clock column measured under contention is not a measurement of the "
            "operator. Re-run on the A800 box, idle, before any timing number is used; the "
            "interaction counts can be used as they stand."
        ),
    }

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"[d8ab] wrote {args.out}")
    print(
        f"[d8ab] within-arm ratio over N={SIZES[0]}->{SIZES[-1]}: "
        f"fixed={out['ratio_within_arm']['fixed']:.6f}  legacy={out['ratio_within_arm']['legacy']:.6f}  "
        f"O(N)={out['o_n_reference']:.6f}  O(NlogN)={out['o_nlogn_reference']:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
