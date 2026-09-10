#!/usr/bin/env python
"""Paired significance test for the physics-injection ablation at equal epochs.

Pairs (physics-injected, pure multipole) runs **by seed index**, so the comparison is a
paired one: the two arms share the data split and the seed, differing only in whether the
far-field acceleration is injected into the node update.

Usage:
    python scripts/paired_significance.py \
        --physics outputs/dist_phys_pk_seed*.json \
        --pure outputs/hmmp_pure_200ep*.json

Reads `final_val_mse` from each JSON. Seed indices are parsed from the file names
(`..._seedN.json`); a file with no `seedN` in its name is treated as seed 0.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import statistics as st


def _seed_of(path: str) -> int:
    m = re.search(r"seed(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else 0


def _collect(patterns: list[str], key: str) -> dict[int, float]:
    out: dict[int, float] = {}
    for pat in patterns:
        for f in sorted(glob.glob(pat)):
            try:
                j = json.load(open(f, encoding="utf-8"))
            except Exception as e:  # noqa: BLE001
                print(f"  [skip] {f}: {type(e).__name__}: {e}")
                continue
            v = j.get(key)
            if v is None:
                print(f"  [skip] {f}: no '{key}'")
                continue
            s = _seed_of(f)
            if s in out:
                print(f"  [warn] seed {s} already present; overwriting with {f}")
            out[s] = float(v)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--physics", nargs="+", required=True, help="physics-injected JSONs (globs ok)")
    ap.add_argument("--pure", nargs="+", required=True, help="pure multipole JSONs (globs ok)")
    ap.add_argument("--key", default="final_val_mse", help="metric field to read")
    args = ap.parse_args()

    phys = _collect(args.physics, args.key)
    pure = _collect(args.pure, args.key)
    print(f"physics seeds: {sorted(phys)}")
    print(f"pure    seeds: {sorted(pure)}")

    seeds = sorted(set(phys) & set(pure))
    if len(seeds) < 2:
        print(f"\nNeed at least 2 paired seeds for a paired test; got {len(seeds)}.")
        return 1

    diffs = [pure[s] - phys[s] for s in seeds]
    n = len(diffs)
    mean_d = st.mean(diffs)
    sd_d = st.stdev(diffs)
    se = sd_d / math.sqrt(n)
    t = mean_d / se if se > 0 else float("inf")
    dof = n - 1

    print(f"\npaired seeds: {seeds}")
    print(f"{'seed':>5} {'physics':>12} {'pure':>12} {'diff':>12}")
    for s in seeds:
        print(f"{s:>5} {phys[s]:>12.6f} {pure[s]:>12.6f} {pure[s] - phys[s]:>12.6f}")

    print(f"\nmean difference = {mean_d:.6f}")
    print(f"sd              = {sd_d:.6f}")
    print(f"n               = {n}   (df = {dof})")
    print(f"Cohen's d       = {mean_d / sd_d:.3f}" if sd_d > 0 else "Cohen's d       = inf")
    print(f"paired t        = {t:.3f}")

    # Two-tailed critical values for p<0.05 (Student t). Kept as a small table so the
    # script never needs SciPy.
    t_crit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
              7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
    crit = t_crit.get(dof)
    if crit is not None:
        verdict = "SIGNIFICANT at p<0.05" if abs(t) > crit else "NOT significant at p<0.05"
        print(f"critical t      = {crit:.3f} (two-tailed p<0.05, df={dof})")
        print(f"verdict         = {verdict}")
    else:
        print(f"verdict         = df={dof} outside the built-in table; use SciPy")

    # Direction check: how many seeds favour physics injection?
    wins = sum(1 for d in diffs if d > 0)
    print(f"sign test       = {wins}/{n} seeds favour the physics-injected model "
          f"(one-sided p = {0.5 ** n:.4f} if all agree)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
