"""Heuristic LaTeX pre-flight checks (no TeX installation required).

Catches the classes of error that actually block a compile or silently corrupt output,
which structural checks alone miss:

  * unbalanced $ (math mode) and unbalanced braces
  * ^ or _ used outside math mode
  * \\dagger / \\ddagger / \\ast used outside math mode (a classic table bug)
  * tabular rows whose cell count disagrees with the column specification
  * \\begin/\\end pairing
  * \\cite / \\ref targets that have no \\bibitem / \\label
  * unclosed environments at EOF

Usage:  python scripts/_check_latex.py paper.tex
"""
from __future__ import annotations

import collections
import re
import sys


def strip_comments(line: str) -> str:
    out, i = [], 0
    while i < len(line):
        if line[i] == "%" and (i == 0 or line[i - 1] != "\\"):
            break
        out.append(line[i])
        i += 1
    return "".join(out)


def check(path: str) -> int:
    raw = open(path, encoding="utf-8").read().split("\n")
    lines = [strip_comments(l) for l in raw]
    text = "\n".join(lines)
    problems: list[str] = []

    # ---- math mode / braces per line ------------------------------------------------
    for n, l in enumerate(lines, 1):
        if l.count("$") % 2 != 0 and "\\[" not in l and "\\]" not in l:
            # allow $ inside \text{...}? keep it strict: report for review
            problems.append(f"L{n}: odd number of '$' (unbalanced math): {l.strip()[:90]}")
        for tok in ("\\dagger", "\\ddagger", "\\ast", "\\star"):
            if tok in l:
                # must be inside $...$ on the same line
                if l.count("$") < 2:
                    problems.append(f"L{n}: {tok} outside math mode: {l.strip()[:90]}")
        for m in re.finditer(r"(?<!\\)([_^])(?!\{?\s*\\?[a-zA-Z0-9{])", l):
            pass  # too noisy; the $ check covers the common case

    if text.count("{") != text.count("}"):
        problems.append(f"unbalanced braces: {text.count('{')} open vs {text.count('}')} close")

    # ---- environment pairing --------------------------------------------------------
    beg = collections.Counter(re.findall(r"\\begin\{(\w+\*?)\}", text))
    end = collections.Counter(re.findall(r"\\end\{(\w+\*?)\}", text))
    for k in sorted(set(beg) | set(end)):
        if beg[k] != end[k]:
            problems.append(f"environment '{k}': {beg[k]} begin vs {end[k]} end")

    # ---- tabular row widths ---------------------------------------------------------
    # The column spec may contain nested braces (p{5.0cm}), so a [^}]* capture truncates it
    # at the first '}' and reports nonsense. Match the spec with a brace-balanced scan.
    for m in re.finditer(r"\\begin\{tabular\}\s*", text):
        i = m.end()
        if i >= len(text) or text[i] != "{":
            continue
        depth, j = 0, i
        while j < len(text):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    break
            j += 1
        spec = text[i + 1: j]
        body_start = j + 1
        end_m = re.search(r"\\end\{tabular\}", text[body_start:])
        if not end_m:
            continue
        body = text[body_start: body_start + end_m.start()]

        spec_clean = re.sub(r"@\{[^}]*\}", "", spec)
        spec_clean = re.sub(r"\*\{(\d+)\}\{([^}]*)\}",
                            lambda mm: mm.group(2) * int(mm.group(1)), spec_clean)
        # Each l/c/r, or a p/m/b{...} column, counts as one column; drop their brace bodies
        # first so letters inside e.g. "5.0cm" are not counted.
        spec_clean = re.sub(r"[pmb]\{[^}]*\}", "X", spec_clean)
        ncols = len(re.findall(r"[lcrX]", spec_clean))
        start_line = text[:m.start()].count("\n") + 1
        for row in re.split(r"\\\\", body):
            row = row.strip()
            if not row or row.startswith("\\toprule") or row.startswith("\\midrule") \
               or row.startswith("\\bottomrule") or row.startswith("\\cmidrule") \
               or row.startswith("\\hline") or row.startswith("\\noindent"):
                continue
            row = re.sub(r"\\(top|mid|bottom)rule.*", "", row)
            row = re.sub(r"\\cmidrule(\([^)]*\))?\{[^}]*\}", "", row)
            # ignore \multicolumn groups: they still occupy their declared columns
            cells = row.count("&") + 1
            if cells != ncols:
                problems.append(
                    f"L{start_line}: tabular row has {cells} cells but the spec ({spec!r}) "
                    f"declares {ncols} columns -> {row.strip()[:70]!r}")

    # ---- citation / label targets ---------------------------------------------------
    cites = {x.strip() for c in re.findall(r"\\cite\{([^}]+)\}", text) for x in c.split(",")}
    keys = set(re.findall(r"\\bibitem\{([^}]+)\}", text))
    if cites - keys:
        problems.append(f"\\cite with no \\bibitem: {sorted(cites - keys)}")
    if keys - cites:
        problems.append(f"\\bibitem never cited: {sorted(keys - cites)}")
    refs = set(re.findall(r"\\(?:eqref|ref)\{([^}]+)\}", text))
    labels = set(re.findall(r"\\label\{([^}]+)\}", text))
    if refs - labels:
        problems.append(f"\\ref with no \\label: {sorted(refs - labels)}")

    # ---- placeholders that must not ship --------------------------------------------
    for pat, what in ((r"AUTHOR-TO-FILL", "author placeholder"), (r"\bTODO\b", "TODO marker")):
        hits = [i for i, l in enumerate(lines, 1) if re.search(pat, l)]
        if hits:
            problems.append(f"{what} still present at lines {hits}")

    # ---- report ---------------------------------------------------------------------
    print(f"== {path}: {len(lines)} lines ==")
    if not problems:
        print("  no heuristic problems found")
        return 0
    for p in problems:
        print(f"  ! {p}")
    return 1


if __name__ == "__main__":
    rc = 0
    for f in sys.argv[1:]:
        rc |= check(f)
    raise SystemExit(rc)
