"""Check that every artifact path named in docs/PROVENANCE.md actually exists.

PROVENANCE.md §2 is the "paper number -> artifact" index: its whole value is that a reader can
follow a number to a file and open it. A path that does not exist is worse than no path, because
it looks like provenance and is not -- and it is invisible to the content gates, none of which
parse PROVENANCE.md. Two such pointers were found on 2026-09-25: `outputs/exact_nbody_fixed.json`
for Table `tab:exact` (the file is committed as
`docs/provenance/artifacts/exact_nbody_fixed.json`), and no §2 entry at all for Table `tab:vjp`.

Only paths in backticks are considered, and only those that look like repository paths, so prose
and shell commands are ignored. `{a,b}` braces and `..` ranges and `*` globs are expanded; a
pattern is satisfied if at least one file matches it.

Usage:  python scripts/_check_provenance_paths.py [--fix-suggest]
Exit:   0 every pointer resolves, 1 something does not.
"""
import glob
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(REPO, "docs", "PROVENANCE.md")

# Directories a pointer may legitimately name a file in.
PREFIXES = ("outputs/", "docs/provenance/", "scripts/", "data_cache/", "figures/")

# Paths that are deliberately written down as things that do NOT exist, because the document is
# describing a defect it repaired. Flagging these would punish the disclosure, and the alternative --
# dropping the path from the note -- would make the note uncheckable.
HISTORICAL = {
    "outputs/exact_nbody_fixed.json":
        "named in the tab:exact repair note as the path that did not exist; the rows now point at "
        "docs/provenance/artifacts/exact_nbody_fixed.json",
}


def backticked_paths(text):
    for m in re.finditer(r"`([^`\n]+)`", text):
        tok = m.group(1).strip()
        if not tok.startswith(PREFIXES):
            continue
        # A pointer is often "path (note)"; keep only the leading token.
        tok = tok.split(" ")[0].rstrip(".,;:")
        yield m.start(), tok


def expand(tok):
    """Expand {a,b} alternation; return the list of concrete patterns."""
    m = re.search(r"\{([^{}]*)\}", tok)
    if not m:
        return [tok]
    # Two brace forms appear in this file and both must expand, or a pointer that resolves gets
    # reported as broken: `{a,b}` lists, and `{0..4}` numeric ranges (e.g. `e4_seed{0..4}_...`).
    # An empty first alternative, as in `{_seed1,_seed2}`, means "with and without".
    spec = m.group(1)
    rng = re.match(r"^(-?\d+)\.\.(-?\d+)$", spec)
    if rng:
        lo, hi = int(rng.group(1)), int(rng.group(2))
        alts = [str(i) for i in range(lo, hi + 1)]
    else:
        alts = spec.split(",")
    out = []
    for a in alts:
        for rest in expand(tok[: m.start()] + a + tok[m.end():]):
            if rest not in out:
                out.append(rest)
    return out


def resolves(tok):
    cands = expand(tok)
    if all(os.path.exists(os.path.join(REPO, c)) for c in cands):
        return True
    if "*" in tok or "?" in tok or "{" in tok:
        return any(glob.glob(os.path.join(REPO, c)) for c in cands)
    return False


def suggest(tok):
    """Look for the same basename elsewhere in the tree, which is the usual repair."""
    base = os.path.basename(tok)
    hits = glob.glob(os.path.join(REPO, "**", base), recursive=True)
    return [os.path.relpath(h, REPO).replace("\\", "/") for h in hits]


def main():
    fix = "--fix-suggest" in sys.argv
    text = open(DOC, encoding="utf-8").read()
    lines = text.splitlines()
    missing, seen = [], 0
    for off, tok in backticked_paths(text):
        seen += 1
        if resolves(tok):
            continue
        if tok in HISTORICAL:
            continue
        line_no = text.count("\n", 0, off) + 1
        missing.append((line_no, tok))
    print("PROVENANCE.md: %d repository paths in backticks, %d do not resolve"
          % (seen, len(missing)))
    for line_no, tok in missing:
        print("  line %-5d %s" % (line_no, tok))
        ctx = lines[line_no - 1].strip()
        print("        %s" % (ctx[:150] + ("..." if len(ctx) > 150 else "")))
        if fix:
            hits = suggest(tok)
            if hits:
                print("        candidate(s): %s" % ", ".join(hits[:4]))
            else:
                print("        candidate(s): none with that basename")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
