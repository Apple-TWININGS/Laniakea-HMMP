"""Quick structural sanity check for a LaTeX manuscript (used during editing, not part of the paper).

Follows ``\\input{...}`` recursively before counting, because the paper's appendix block lives in a
shared ``appendices.tex`` that both venue versions include. Without that, every appendix label looks
undefined and the table count is wrong -- which is the same failure mode this file has already had
once (a ``\\bibitem`` regex that could not match, so a check that could never fail).

Usage:
    python scripts/_check_tex.py [main.tex]
"""
from __future__ import annotations

import collections
import os
import re
import sys


def load_with_inputs(path: str, seen: set[str] | None = None) -> str:
    """Return `path` with every \\input{...} expanded, guard against cycles."""
    seen = seen or set()
    real = os.path.abspath(path)
    if real in seen:
        return ""
    seen.add(real)
    base = os.path.dirname(real)
    text = open(real, encoding="utf-8").read()

    def repl(m: re.Match) -> str:
        target = m.group(1).strip()
        for cand in (target, target + ".tex"):
            full = os.path.join(base, cand)
            if os.path.exists(full):
                return load_with_inputs(full, seen)
        return ""  # missing include: leave nothing, the compile is the authority on that

    return re.sub(r"\\input\{([^}]+)\}", repl, text)


def main() -> int:
    # Resolve the default against the repo root, not the caller's cwd. As a bare relative name this
    # raised FileNotFoundError whenever the script was invoked from anywhere but the repo root -- and
    # this script's whole history is checks that quietly stopped checking, so a crash that produces no
    # verdict line is not an acceptable failure mode for it.
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(repo, "paper.tex")
    t = load_with_inputs(path)
    n_inputs = len(re.findall(r"\\input\{", open(path, encoding="utf-8").read()))
    print(f"main: {path}   inputs followed: {n_inputs}   expanded lines: {t.count(chr(10))}")

    beg = collections.Counter(re.findall(r"\\begin\{(\w+\*?)\}", t))
    end = collections.Counter(re.findall(r"\\end\{(\w+\*?)\}", t))
    bad = [k for k in set(beg) | set(end) if beg[k] != end[k]]
    print("env mismatch:", bad or "NONE")
    print("tables:", t.count("\\begin{table}"), "/", t.count("\\end{table}"))
    print("tabul (not tabular):", len(re.findall(r"\\begin\{tabular\}", t)), "/",
          len(re.findall(r"\\end\{tabular\}", t)))

    # Must accept the natbib family, not just \cite: the AASTeX Guide asks for \citep/\citet, and a
    # pattern that only knows the deprecated form reports every reference as uncited once the
    # manuscript is converted -- a large, confident, wrong answer. Optional arguments and the
    # starred form included.
    CITE_RE = r"\\(?:cite|citep|citet|citealp|citeauthor|Cite|Citep|Citet)\*?(?:\[[^\]]*\])*\{([^}]+)\}"
    cites = {x.strip() for c in re.findall(CITE_RE, t) for x in c.split(",")}
    # The pattern must allow the optional argument: \bibitem[Author(Year)]{key}. A bare
    # r"\\bibitem\{([^}]+)\}" matches nothing here, which silently made both lines below vacuous.
    keys = set(re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]+)\}", t))
    n_cite_cmds = len(re.findall(r"\\(?:cite|citep|citet)", t))
    print(f"citation commands found: {n_cite_cmds}   distinct keys cited: {len(cites)}"
          f"{chr(10) if n_cite_cmds else '   <-- NO CITATIONS MATCHED, this check is not running'}")
    print("missing cites:", sorted(cites - keys) or "NONE")
    print("uncited bibitems:", sorted(keys - cites) or "NONE")

    refs = set(re.findall(r"\\eqref\{([^}]+)\}", t)) | set(re.findall(r"\\ref\{([^}]+)\}", t))
    labels = set(re.findall(r"\\label\{([^}]+)\}", t))
    print("undefined refs:", sorted(refs - labels) or "NONE")

    ab = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", t, re.S)
    print("abstract words:", len(ab.group(1).split()) if ab else "N/A")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
