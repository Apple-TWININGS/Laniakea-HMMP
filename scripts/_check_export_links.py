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

# Paths that appear in prose and are deliberately not shipped, with the reason. Anything else that
# dangles is a defect. Keep this list short: every entry is a broken instruction to a reader.
EXPECTED_ABSENT: dict[str, str] = {}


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
    control_hits = 0
    searchable = 0
    for rel in sorted(present):
        if not rel.endswith((".md", ".py", ".tex", ".yaml", ".yml", ".sh", ".cfg", ".toml", ".txt")):
            continue
        path = os.path.join(root, rel.replace("/", os.sep))
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        searchable += 1
        if re.search(r"docs/PROVENANCE\.md|PROVENANCE\.md", text):
            control_hits += 1
        for m in PAT.finditer(text):
            ref = m.group(1)
            verdict = is_shipped(ref)
            if verdict is False:
                line = text[: m.start()].count("\n") + 1
                dangling.append((rel, f"{ref}  (line {line})"))

    print(f"export   : {root}")
    print(f"files    : {len(present)}   text files scanned: {searchable}")
    print(f"control  : {control_hits} file(s) mention PROVENANCE.md"
          f"{'' if control_hits else '   <-- CONTROL DEAD, this check is not running'}")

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
