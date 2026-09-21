#!/usr/bin/env python
"""Guard against number drift between the two venue versions of this paper.

`paper.tex` (AAS Journals) is the single source of truth for every measured number.
`paper_icml.tex` is *derived* from it by `scripts/make_icml_version.py` -- the shared body is copied
verbatim and only whole subsections are stubbed out -- so any number appearing in the ICML version
must also appear in the AAS version. If one does not, either a measured value was edited in the wrong
file or the generator invented something.

This is a mechanical check on purpose. This project has repeatedly found that a claim which *should*
hold is not the same as a claim that has been *tested* -- an uncommitted artifact, a citation checker
that could not match, an integrity script that crashed and read as a pass. Two files that must agree
are exactly that situation, so the agreement is asserted rather than trusted.

Usage:
    python scripts/check_version_consistency.py     # exits non-zero on any ICML-only number
"""
from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AAS = os.path.join(ROOT, "paper.tex")
ICML = os.path.join(ROOT, "paper_icml.tex")

# Numbers that legitimately appear only in the ICML version, with the reason. Keep this list short
# and justified: every entry is a place where the guard has been told to stop looking, so an entry
# added to silence a real discrepancy defeats the check.
ALLOWED_ICML_ONLY: set[str] = {
    # 只出现在 ICML 版**自己的摘要字面量**里（make_icml_version.py 的 ABSTRACT，
    # "$1.64$M far-field"）。两版的摘要是**有意分开写**的 —— 生成器 docstring 写明
    # "the abstract and the Related Work section are written here on purpose, because
    # that is exactly where the framing has to differ"。共用正文里没有这个数。
    # 2026-09-21 核实：paper_icml.tex:46 落在 \begin{abstract}…\end{abstract} 块内，
    # 而 paper.tex 全文不含 1.64。
    "1.64",
    "2026",   # \usepackage{icml2026} -- the style file's own name, not a measured value
}

NUM = re.compile(r"\d+(?:\.\d+)?")


def numbers_in(path: str) -> dict[str, int]:
    t = open(path, encoding="utf-8").read()
    t = re.sub(r"\\input\{[^}]+\}", "", t)          # the shared appendix is not the divergence risk
    t = re.sub(r"(?m)^%.*$", "", t)                  # drop comments
    # Venue-specific bibliographies are expected to differ (the ICML version carries the ML entries
    # the journal version deliberately drops), and a reference year is not a measured value. Compare
    # the body only.
    t = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", t, flags=re.S)
    # Drop citation/ref/label ARGUMENTS before tokenising. Keys such as `hamilton2017` embed a year
    # and `tab:sampled` embeds nothing, but a bare digit-scan reads the year out of the key and reports
    # it as an ICML-only number -- a tokeniser bug that looks exactly like real drift.
    t = re.sub(r"\\(?:cite|citep|citet|ref|eqref|label|input)\{[^}]*\}", "", t)
    t = t.replace("{,}", "").replace(",", "")
    out: dict[str, int] = {}
    for m in NUM.finditer(t):
        out[m.group(0)] = out.get(m.group(0), 0) + 1
    return out


def main() -> int:
    if not os.path.exists(ICML):
        print("paper_icml.tex absent -- run scripts/make_icml_version.py first")
        return 1
    aas, icml = numbers_in(AAS), numbers_in(ICML)

    only_icml = {k: v for k, v in icml.items() if k not in aas and k not in ALLOWED_ICML_ONLY}
    print(f"distinct numeric tokens: AAS {len(aas)}, ICML {len(icml)}")
    print(f"shared body must be a subset; ICML-only tokens not on the allow-list are drift\n")

    if only_icml:
        print(f"DRIFT: {len(only_icml)} numeric token(s) appear only in paper_icml.tex:")
        for k in sorted(only_icml, key=lambda s: -only_icml[s]):
            print(f"   {k}   x{only_icml[k]}")
        print("\nEither the value was edited in the derived file (edit paper.tex and regenerate),")
        print("or it is legitimately venue-specific (justify it in ALLOWED_ICML_ONLY).")
        return 1

    print("OK: every number in paper_icml.tex also appears in paper.tex -- no drift.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
