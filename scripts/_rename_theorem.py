"""Rename Theorem 3.1 -> Proposition 3.1 across the documents (one-off editing helper).

The result is conditional on Assumptions A1-A3 and its proof is explicitly a sketch, so
"Theorem" overstates it; the body already says the multipole-order dependence is not
verified and that A3 is assumed rather than derived.
"""
from __future__ import annotations

import io
import re
import sys

FILES = ["paper.tex", "PAPER_v2.md", "README.md", "docs/DERIVATION.md"]

for path in FILES:
    try:
        t = io.open(path, encoding="utf-8").read()
    except FileNotFoundError:
        print(f"  skip {path} (missing)")
        continue
    orig = t
    # Title-case references
    t = t.replace("Theorem~3.1", "Proposition~3.1")
    t = t.replace("Theorem 3.1", "Proposition 3.1")
    # Lowercase generic references
    t = t.replace("the theorem's dependence", "the bound's dependence")
    t = t.replace("the theorem needs", "the proposition needs")
    t = t.replace("in the theorem is the", "in the proposition is the")
    # README's marketing phrasing
    t = t.replace("**A provable error bound.** A Theorem bounding",
                  "**A conditional error bound.** A Proposition bounding")
    if t != orig:
        io.open(path, "w", encoding="utf-8").write(t)
        n = len(re.findall(r"Proposition[~ ]3\.1", t))
        print(f"  updated {path}  (now {n} 'Proposition 3.1' references)")
    else:
        print(f"  unchanged {path}")
