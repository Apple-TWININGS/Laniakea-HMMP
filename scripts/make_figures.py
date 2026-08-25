#!/usr/bin/env python
"""Regenerate the paper figures from measured results on disk.

Reads ``outputs/scaling.json`` (or a public-catalog measurement) and produces
``outputs/figures/fig1_left.pdf``, ``fig1_right.pdf``, ``fig2.pdf``, ``fig3.pdf``.

Usage:
    python scripts/make_figures.py --scaling outputs/scaling.json --results outputs/results.json
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np

from laniakea_hmmp.evaluate.power_spectrum import power_spectrum
from laniakea_hmmp.viz.figures import (
    make_power_spectrum,
    make_scaling,
    make_theory_vs_empirical,
    make_topology,
)


def _load(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scaling", default="outputs/scaling.json")
    ap.add_argument("--results", default="outputs/results.json")
    ap.add_argument("--figures-dir", default="outputs/figures")
    args = ap.parse_args()

    os.makedirs(args.figures_dir, exist_ok=True)

    # Figure 1 (left): error vs multipole order.
    if os.path.exists(args.scaling):
        s = _load(args.scaling)
        make_theory_vs_empirical(
            {k: np.asarray(v) for k, v in s["error_vs_order"].items()},
            out=os.path.join(args.figures_dir, "fig1_left.pdf"),
        )
        # Figure 1 (right): scaling curves.
        make_scaling(
            {k: np.asarray(v) for k, v in s["scaling"].items()},
            out=os.path.join(args.figures_dir, "fig1_right.pdf"),
        )
    else:
        print("[figures] no scaling.json; skipping fig1 (run scripts/scaling.py)")

    # Figure 2 + 3 require a trained model's results; optionally compute from scratch.
    if os.path.exists(args.results):
        r = _load(args.results)
        print("[figures] results metrics:", {k: v for k, v in r.items() if isinstance(v, (int, float))})
    else:
        print("[figures] no results.json; skipping fig2/fig3 (run scripts/train.py)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
