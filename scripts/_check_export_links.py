"""Find references, inside the export set, to files the export does not contain.

Why this exists. The export is about to become the public repository the paper cites by URL, so a
reader will be told to open whatever the exported files point at. `_retag_and_rebuild.py` assembles
the export from an exclusion list, and nothing checked that the *survivors* do not reference the
excluded. Six such references exist, and they were found by hand -- which is how the dangling
"D7 of docs/PROVENANCE.md" survived in `appendices.tex` until someone read the paragraph. This makes
the check mechanical.

A run that crashes must not read as a pass, so this exits non-zero on any dangling reference, and it
prints a positive control first: a reference it is expected to find. If the control line ever stops
appearing, the checker has stopped checking.

Usage:
    python scripts/_check_export_links.py <export-dir>
"""
from __future__ import annotations

import os
import re
import sys

# Paths a shipped file mentions on purpose even though the export does not contain them. Every entry
# is a decision, not a suppression: a path belongs here only if the mention is NOT an instruction to
# open that file. Anything else that dangles is a defect.
EXPECTED_ABSENT: dict[str, str] = {
    "figures/vis_slice.png":
        "output path written by scripts/plot_vis.py (--out default and usage example), not an input",
    "figures/fig1_summary.png":
        "named in README only to record that the embed was removed; no script produces this file",
    "tests/test_slow.py":
        "pytest --ignore target in pyproject.toml; a directive, not a pointer, and absent is legal",
    "tests/test_tree.py":
        "path in the sibling DSA-HMMP-Algorithm repository, not in this one",
    "docs/REPRODUCTION.md":
        "deliberately not released (pre-D8 numbers presented as current); README names it to explain "
        "that absence",
}


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: _check_export_links.py <export-dir>")
        return 2
    root = os.path.abspath(sys.argv[1])
    if not os.path.isdir(root):
        print(f"FAILED: not a directory: {root}")
        return 2

    present: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for fn in filenames:
            present.add(os.path.relpath(os.path.join(dirpath, fn), root).replace(os.sep, "/"))

    # Reference patterns: a repo-relative path with a known top-level directory and an extension.
    # Deliberately conservative -- it must not fire on prose like "scripts/ regenerates".
    PAT = re.compile(
        r"(?<![\w/.-])((?:docs|scripts|src|configs|tests|figures|data|icml)/[\w./-]+\.(?:md|py|tex|yaml|yml|json|sh|sty|bst|csv|npz|pdf|png))"
    )

    def is_shipped(ref: str) -> bool | None:
        if ref in present:
            return True
        if ref in EXPECTED_ABSENT:
            return None  # known and accepted
        # a directory prefix may be shipped even when the literal path is not
        return False

    dangling: list[tuple[str, str]] = []
    accepted: dict[str, list[str]] = {}
    control_hits = 0
    searchable = 0
    # This file defines the whitelist, so its own literals are not referrers. Listing it as one would
    # make every accepted entry look as if a shipped source depended on it.
    SELF = os.path.basename(__file__)
    for rel in sorted(present):
        if not rel.endswith((".md", ".py", ".tex", ".yaml", ".yml", ".sh", ".cfg", ".toml", ".txt")):
            continue
        path = os.path.join(root, rel.replace("/", os.sep))
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        searchable += 1
        is_self = os.path.basename(rel) == SELF
        if re.search(r"docs/PROVENANCE\.md|PROVENANCE\.md", text):
            control_hits += 1
        for m in PAT.finditer(text):
            ref = m.group(1)
            verdict = is_shipped(ref)
            if verdict is False:
                line = text[: m.start()].count("\n") + 1
                dangling.append((rel, f"{ref}  (line {line})"))
            elif verdict is None and not is_self:
                accepted.setdefault(ref, []).append(rel)

    print(f"export   : {root}")
    print(f"files    : {len(present)}   text files scanned: {searchable}")
    print(f"control  : {control_hits} file(s) mention PROVENANCE.md"
          f"{'' if control_hits else '   <-- CONTROL DEAD, this check is not running'}")

    # A whitelist that prints nothing is a silent suppression, which is the failure mode this whole
    # script exists to avoid. Show every accepted mention, with its reason and its referrers.
    if accepted:
        print(f"\naccepted : {len(accepted)} deliberately-absent path(s) mentioned by shipped files")
        for ref in sorted(accepted):
            print(f"  ~ {ref}")
            print(f"      why : {EXPECTED_ABSENT[ref]}")
            for src in sorted(set(accepted[ref])):
                print(f"      from: {src}")

    if not dangling:
        print("\nOK: no reference from a shipped file to an unshipped one")
        return 0

    # group by the referenced target, which is what has to be fixed
    by_target: dict[str, list[str]] = {}
    for src, dst in dangling:
        target = dst.split("  (line")[0]
        by_target.setdefault(target, []).append(src)

    print(f"\nDANGLING: {len(dangling)} reference(s) to {len(by_target)} unshipped path(s)")
    for target in sorted(by_target):
        print(f"\n  -> {target}")
        for src in sorted(set(by_target[target])):
            print(f"       referenced by {src}")

    print("\nFAILED: a shipped file points at a file the export excludes")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
