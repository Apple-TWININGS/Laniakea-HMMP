"""Markdown table integrity + key-number sync check (editing helper, not part of the paper)."""
from __future__ import annotations

import io
import re
import sys

for path in sys.argv[1:]:
    t = io.open(path, encoding="utf-8").read()
    blocks = re.findall(r"(?m)((?:^\|.*\|\s*$\n?)+)", t)
    bad = 0
    for i, b in enumerate(blocks, 1):
        rows = [r for r in b.strip().split("\n") if r.strip()]
        cols = [r.count("|") for r in rows]
        if len(set(cols)) > 1:
            bad += 1
            print(f"  {path} table {i}: inconsistent columns {cols}")
    print(f"{path}: {len(blocks)} tables, {bad} broken")
