#!/usr/bin/env python
"""Paired test over all available seeds, reading both arms from the run directory."""
from __future__ import annotations

import glob
import json
import math
import os
import re
import statistics as st

BASE = os.environ.get("OUTDIR", "/root/autodl-tmp/outputs")


def seed_of(path: str) -> int:
    m = re.search(r"seed(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else 0


def collect(patterns):
    out = {}
    for pat in patterns:
        for f in sorted(glob.glob(os.path.join(BASE, pat))):
            try:
                j = json.load(open(f, encoding="utf-8"))
            except Exception as e:
                print(f"  [skip] {f}: {e}")
                continue
            v = j.get("final_val_mse")
            if v is None:
                continue
            out[seed_of(f)] = (float(v), j.get("power_spectrum_error"), os.path.basename(f))
    return out


phys = collect(["dist_phys_pk_seed*.json"])
pure = collect(["pure_200ep_seed*.json", "hmmp_pure_200ep_seed*.json", "hmmp_pure_200ep.json"])

print("physics seeds:", sorted(phys))
print("pure    seeds:", sorted(pure))
seeds = sorted(set(phys) & set(pure))
print(f"\npaired seeds: {seeds}  (n={len(seeds)})")
print(f"{'seed':>4} {'physics':>11} {'pure':>11} {'diff(pure-phys)':>17}")
diffs = []
for s in seeds:
    d = pure[s][0] - phys[s][0]
    diffs.append(d)
    print(f"{s:>4} {phys[s][0]:>11.6f} {pure[s][0]:>11.6f} {d:>17.6f}")

n = len(diffs)
m, sd = st.mean(diffs), st.stdev(diffs)
t = m / (sd / math.sqrt(n)) if sd > 0 else float("inf")
print(f"\nphysics mean = {st.mean([phys[s][0] for s in seeds]):.6f} "
      f"+- {st.stdev([phys[s][0] for s in seeds]):.6f}")
print(f"pure    mean = {st.mean([pure[s][0] for s in seeds]):.6f} "
      f"+- {st.stdev([pure[s][0] for s in seeds]):.6f}")
print(f"mean paired difference = {m:.6f}  (positive = physics better)")
print(f"sd = {sd:.6f}   n = {n}   df = {n-1}")
print(f"paired t = {t:.3f}")

crit = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
        7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}.get(n - 1)
if crit:
    print(f"critical t (two-tailed p<0.05, df={n-1}) = {crit:.3f}")
    print(f"VERDICT: {'SIGNIFICANT' if abs(t) > crit else 'NOT significant at p<0.05'}")
wins = sum(1 for d in diffs if d > 0)
print(f"sign test: {wins}/{n} seeds favour physics (one-sided p={0.5**n:.4f} if all agree)")

print("\nP(k) by seed (the outlier problem):")
for arm, d in (("physics", phys), ("pure", pure)):
    vals = [d[s][1] for s in seeds]
    print(f"  {arm:8s}: " + "  ".join(f"{v:.4f}" if v is not None else "  None" for v in vals))
