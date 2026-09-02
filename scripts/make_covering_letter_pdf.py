#!/usr/bin/env python
"""Render covering_letter.md (ASCII text) to a clean PDF using matplotlib.

Matplotlib is a lightweight dependency already present in the CPU venv (no LaTeX /
reportlab needed). The letter is English/ASCII, so a simple text renderer suffices.
"""
from __future__ import annotations

import argparse
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def text_to_pdf(md_path: str, out_pdf: str) -> None:
    with open(md_path, encoding="utf-8") as fh:
        lines = fh.read().splitlines()

    # Strip markdown syntax for a clean text render (keep headings/bullets).
    text_lines = []
    for ln in lines:
        s = ln.rstrip()
        if s.startswith("# "):
            text_lines.append(("TITLE", s[2:].strip()))
        elif s.startswith("## "):
            text_lines.append(("H2", s[3:].strip()))
        elif s.startswith("- "):
            text_lines.append(("BULLET", s[2:].strip()))
        elif s.strip() == "---":
            text_lines.append(("RULER", ""))
        elif s.strip() == "":
            text_lines.append(("SPACE", ""))
        else:
            text_lines.append(("BODY", s.strip()))

    fig = plt.figure(figsize=(8.5, 11))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    y = 0.97
    ax.text(0.05, y, "Covering Letter", fontweight="bold", fontsize=15, transform=ax.transAxes)
    y -= 0.05

    for kind, txt in text_lines:
        if kind == "TITLE":
            ax.text(0.05, y, txt, fontweight="bold", fontsize=13, transform=ax.transAxes)
            y -= 0.035
        elif kind == "H2":
            ax.text(0.05, y, txt, fontweight="bold", fontsize=11, transform=ax.transAxes)
            y -= 0.03
        elif kind == "BULLET":
            ax.text(0.07, y, "- " + txt, fontsize=9.5, transform=ax.transAxes)
            y -= 0.025
        elif kind == "RULER":
            ax.plot([0.05, 0.95], [y, y], color="0.7", lw=0.8, transform=ax.transAxes)
            y -= 0.03
        elif kind == "SPACE":
            y -= 0.015
        else:
            ax.text(0.05, y, txt, fontsize=9.5, transform=ax.transAxes)
            y -= 0.025
        if y < 0.05:
            break  # page limit for readability; letter fits in ~1-2 pages

    plt.savefig(out_pdf, format="pdf")
    plt.close(fig)
    print(f"wrote {out_pdf}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="covering_letter.md")
    ap.add_argument("--out", default="covering_letter.pdf")
    args = ap.parse_args()
    text_to_pdf(args.md, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
