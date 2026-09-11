"""One-off: remove the remaining marketing uses of "provable" (the bound is conditional)."""
from __future__ import annotations

import io

EDITS = [
    ("PAPER_v2.md",
     "1. **Algorithmic.** HMMP provides a provable error bound for tree-based message passing",
     "1. **Algorithmic.** HMMP provides a conditional error bound for tree-based message passing"),
    ("PAPER_v2.md",
     "GNNs to 2.3M-node cosmic graphs with a provable error bound. On a real CAMELS dark",
     "GNNs to 2.3M-node cosmic graphs with a conditional error bound. On a real CAMELS dark"),
    ("PAPER_v2.md",
     '**On "provable":**',
     '**On the bound being conditional:**'),
    ("docs/DERIVATION.md",
     'It is the evidence page that every "provable error bound" statement in `paper.tex` and',
     "It is the evidence page behind the conditional error bound (Proposition 3.1) in `paper.tex` and"),
    ("docs/DERIVATION.md",
     r"4. **Combine.** Substituting $\epsilon = C_p(R/r)^{p+2}\|h\|/\ell$ gives the theorem.",
     r"4. **Combine.** Substituting $\epsilon = C_p(R/r)^{p+2}\|h\|/\ell$ gives the proposition."),
    ("paper.tex",
     '\\noindent\\emph{On "provable".}',
     '\\noindent\\emph{On the word ``provable\'\'.}'),
]

for path, old, new in EDITS:
    try:
        t = io.open(path, encoding="utf-8").read()
    except FileNotFoundError:
        print(f"  MISSING FILE {path}")
        continue
    if old in t:
        io.open(path, "w", encoding="utf-8").write(t.replace(old, new, 1))
        print(f"  OK   {path}")
    else:
        print(f"  MISS {path}  <<{old[:55]}>>")
