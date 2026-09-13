#!/usr/bin/env python
"""Does every number printed in a table resolve to a committed artifact?

`docs/provenance/artifacts/MANIFEST.md` states the rule — a number quoted in `paper.tex` must have its
artifact in that directory — and this script enforces it for the accuracy table, which is the one
that matters most. It exists because the rule was violated three times without anyone noticing:
once for the leak-free control, once for the whole withdrawn density task, and once for the two
16.7M rows of `tab:sampled` that the paper's *title* rests on. In each case the run was real and the
numbers were correct; the artifacts were simply sitting in the GPU instance's `outputs/`, and
`outputs/` is gitignored.

The published values are parsed out of `paper.tex` rather than hardcoded, so the tool cannot drift
away from the document it is checking.

Usage:
    python scripts/audit_table_sources.py                 # checks tab:sampled
    python scripts/audit_table_sources.py --label tab:vjp
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ART = os.path.join(ROOT, "docs", "provenance", "artifacts")
PAPER = os.path.join(ROOT, "paper.tex")


def _num(s: str) -> int:
    """'16{,}777{,}216' or '$2{,}300{,}000$' -> 16777216"""
    return int(re.sub(r"[^0-9]", "", s))


def parse_force_tidal_table(label: str) -> list[tuple[int, int, float, float]]:
    """Rows of the form `$N$ & $Q$ & force & tidal & ...` inside the tabular that follows `label`."""
    t = open(PAPER, encoding="utf-8").read()
    i = t.index(label)
    j = t.index(r"\begin{tabular}", i)
    k = t.index(r"\end{tabular}", j)
    block = t[j:k]
    rows = []
    for line in block.splitlines():
        m = re.match(
            r"\s*\$([0-9,{}\\\\ ]+)\$\s*&\s*\$([0-9,{}\\\\ ]+)\$\s*&\s*"
            r"([0-9.]+)\s*&\s*([0-9.]+)\s*&",
            line,
        )
        if m:
            rows.append((_num(m.group(1)), _num(m.group(2)),
                         float(m.group(3)), float(m.group(4))))
    return rows


def index_artifacts() -> list[tuple[str, float, float]]:
    pairs = []
    for p in sorted(glob.glob(os.path.join(ART, "*.json"))):
        try:
            j = json.load(open(p, encoding="utf-8"))
        except Exception:
            continue
        stack = [j]
        while stack:
            node = stack.pop()
            if isinstance(node, dict):
                f, tl = node.get("force"), node.get("tidal")
                if isinstance(f, dict) and isinstance(tl, dict):
                    fe, te = f.get("mean_rel_err"), tl.get("mean_rel_err")
                    if fe is not None and te is not None:
                        pairs.append((os.path.basename(p), float(fe), float(te)))
                stack.extend(node.values())
            elif isinstance(node, list):
                stack.extend(node)
    return pairs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="label{tab:sampled}")
    ap.add_argument("--decimals", type=int, default=6,
                    help="decimals printed in the table; sets the match tolerance to half a unit "
                         "in the last printed place")
    args = ap.parse_args()

    tol = 0.5 * 10 ** (-args.decimals)
    rows = parse_force_tidal_table(args.label)
    pairs = index_artifacts()
    n_json = len(glob.glob(os.path.join(ART, "*.json")))
    print(f"parsed {len(rows)} rows from {args.label}")
    print(f"indexed {len(pairs)} (force, tidal) pairs from {n_json} committed artifacts")
    print(f"match tolerance {tol:g} (half a unit in the last printed place)")
    print()

    lost = 0
    for n, q, f, tl in rows:
        hits = [name for name, af, at in pairs if abs(af - f) <= tol and abs(at - tl) <= tol]
        if not hits:
            lost += 1
        print(f"  {'OK  ' if hits else 'LOST'} N={n:>10,} Q={q:<5} force={f:.6f} tidal={tl:.6f}"
              f"   {hits[0] if hits else '-'}")
    print()
    print(f"{len(rows) - lost} of {len(rows)} rows resolve to a committed artifact")
    return 1 if lost else 0


if __name__ == "__main__":
    sys.exit(main())
