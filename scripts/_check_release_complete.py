"""Assert this checkout contains nothing that git does not track.

Why this exists. The release is assembled by copying the files the *source* repository tracks into a
fresh repository and committing them. That fresh repository carries the same `.gitignore`, and a plain
`git add -A` re-applies it -- so 32 files under `docs/provenance/` were copied and then silently left
out of the commit. They are the training and validation logs that `docs/PROVENANCE.md` cites as the
artifacts behind the paper's numbers, matched by `*.log` at `.gitignore:51`. The release shipped
without its evidence trail, and nothing noticed, because a count of files written is not a count of
files committed.

In a fresh clone this check passes trivially: everything in a clone is tracked by definition. The
failure mode lives in the *build directory*, one step before the commit, which is exactly where it is
worth being able to run.

Usage:
    python scripts/_check_release_complete.py [directory]
"""
from __future__ import annotations

import os
import subprocess
import sys

# Directories that any used checkout grows on its own. They are not evidence of an incomplete release,
# and a guard that fails on them fails every time someone runs the tests -- which is how a guard gets
# ignored. They are reported, not counted.
GENERATED_DIRS = ("__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache",
                  ".ipynb_checkpoints", ".tox", ".nox", "node_modules")
GENERATED_SUFFIXES = (".pyc", ".pyo", ".egg-info", ".coverage")


def is_generated(rel: str) -> bool:
    parts = rel.split("/")
    if any(p in GENERATED_DIRS or p.endswith(".egg-info") for p in parts):
        return True
    return rel.endswith(GENERATED_SUFFIXES)


def main() -> int:
    root = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else \
        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if not os.path.isdir(root):
        print(f"FAILED: not a directory: {root}")
        return 2

    try:
        out = subprocess.run(["git", "-C", root, "ls-files"],
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    except FileNotFoundError:
        print("FAILED: git not found on PATH; cannot enumerate tracked files")
        return 2
    if out.returncode != 0:
        print("FAILED: git ls-files failed -- is this a git repository?\n"
              + out.stdout.decode("utf-8", "replace"))
        return 2

    tracked = {f for f in out.stdout.decode("utf-8", "replace").split("\n") if f.strip()}

    on_disk: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d != ".git"]
        for fn in filenames:
            on_disk.add(os.path.relpath(os.path.join(dirpath, fn), root).replace(os.sep, "/"))

    untracked = sorted(on_disk - tracked)
    dropped = [f for f in untracked if not is_generated(f)]
    generated = [f for f in untracked if is_generated(f)]
    absent = sorted(tracked - on_disk)

    print(f"directory : {root}")
    print(f"on disk   : {len(on_disk)}   tracked: {len(tracked)}")
    print(f"control   : {len(tracked)} tracked file(s) enumerated"
          f"{'' if tracked else '   <-- NOTHING TRACKED, this check is not running'}")

    if absent:
        print(f"\n  note: {len(absent)} tracked file(s) are absent from the working tree "
              f"(a fresh clone is unaffected; listed for information)")
        for f in absent[:10]:
            print(f"        {f}")
        if len(absent) > 10:
            print(f"        ... and {len(absent) - 10} more")

    if generated:
        print(f"\n  note: {len(generated)} generated file(s) present and untracked "
              f"(bytecode and test caches; not evidence of anything). "
              f"Interpretation: a checkout that has been run, not a broken release.")
        for f in generated[:6]:
            print(f"        {f}")
        if len(generated) > 6:
            print(f"        ... and {len(generated) - 6} more")

    if dropped:
        print(f"\n  UNTRACKED: {len(dropped)} file(s) present here but not in the commit")
        by_dir: dict[str, int] = {}
        for f in dropped:
            by_dir[os.path.dirname(f) or "."] = by_dir.get(os.path.dirname(f) or ".", 0) + 1
        for d in sorted(by_dir):
            print(f"        {d}/  x{by_dir[d]}")
        print("\n  Hint: if these were copied in deliberately, the commit used `git add -A`; add `-f`.")
        print(f"\nFAILED: {len(dropped)} file(s) would be missing from the release")
        return 1

    print("\nPASSED: every non-generated file in this directory is tracked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
