"""Refresh the in-repository backup snapshot at `backup/`, and write its manifest.

Why this exists, and why it is not a second copy of the project:

A separate top-level backup directory made the same files appear twice with slightly different
contents, which is worse than having no backup -- a reader (or a reviewer) cannot tell which copy a
number came from, and an out-of-date duplicate silently outlives the real file. So the backup lives
*inside* the project, under one dot-directory that git ignores, and carries a manifest saying exactly
what it is: the manuscript sources plus the build outputs that git cannot hold.

What is copied, and what is deliberately not:

  manuscript/   the sources as of the commit in the manifest. Redundant with git on purpose: this is
                the copy that survives a `git` mistake, and it is what a human opens first.
  build/        the artifacts git cannot hold -- paper.pdf, paper_icml.pdf, the derived
                paper_icml.tex, covering_letter.pdf and the TeX logs -- because they are gitignored
                and rebuilding needs a pinned tectonic bundle (docs/CHECKS.md §2).
  NOT copied:   data_cache/ (7.8 GB of inputs, reproducible from their documented sources), .venv/,
                outputs/ (already tracked or deliberately uncommitted -- see docs/CHECKS.md item 27).

Usage:  python scripts/make_backup.py [--check]
        --check reports staleness and exits 1 if the snapshot is older than the current HEAD,
        without writing anything.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BACKUP = os.path.join(REPO, "backup")

MANUSCRIPT = [
    "paper.tex",
    "appendices.tex",
    "covering_letter.md",
    "README.md",
    "docs/PROVENANCE.md",
    "docs/CHECKS.md",
    "docs/ERRATA_FORMULAS.md",
]
BUILD = [
    "paper.pdf",
    "paper_icml.pdf",
    "paper_icml.tex",
    "covering_letter.pdf",
    "paper.log",
    "paper_icml.log",
]


def git(*args):
    try:
        out = subprocess.run(["git"] + list(args), cwd=REPO, capture_output=True, text=True)
        return out.stdout.strip()
    except OSError:
        return ""


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_group(names, dest):
    os.makedirs(dest, exist_ok=True)
    copied = []
    for rel in names:
        src = os.path.join(REPO, rel)
        if not os.path.exists(src):
            continue
        dst = os.path.join(dest, os.path.basename(rel))
        shutil.copy2(src, dst)
        copied.append({"path": rel, "bytes": os.path.getsize(dst), "sha256": sha256(dst)[:16]})
    return copied


def is_stale():
    marker = os.path.join(BACKUP, "MANIFEST.json")
    if not os.path.exists(marker):
        return True, "no manifest"
    try:
        old = json.load(open(marker, encoding="utf-8")).get("commit")
    except (OSError, ValueError):
        return True, "unreadable manifest"
    head = git("rev-parse", "HEAD")
    return (old != head), "snapshot at %s, HEAD at %s" % (str(old)[:8], head[:8])


def main():
    check_only = "--check" in sys.argv
    stale, why = is_stale()
    if check_only:
        print("backup %s: %s" % ("STALE" if stale else "current", why))
        return 1 if stale else 0

    if os.path.isdir(BACKUP):
        shutil.rmtree(BACKUP)
    man = copy_group(MANUSCRIPT, os.path.join(BACKUP, "manuscript"))
    build = copy_group(BUILD, os.path.join(BACKUP, "build"))

    commit = git("rev-parse", "HEAD")
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "commit": commit,
        "commit_subject": git("log", "-1", "--pretty=%s"),
        "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
        "origin": git("config", "--get", "remote.origin.url"),
        "manuscript": man,
        "build": build,
        "not_backed_up": [
            "data_cache/ (7.8 GB of simulation inputs; reproducible from their documented sources)",
            ".venv/ (reinstall from pyproject.toml)",
            "outputs/ (tracked files are in git; untracked ones are catalogued in docs/CHECKS.md item 27)",
        ],
        "rebuild": (
            "tectonic -X compile paper.tex --keep-logs "
            "-b https://relay.fullyjustified.net/default_bundle_v33.tar --only-cached "
            "(then the same for paper_icml.tex, after scripts/make_icml_version.py)"
        ),
    }
    with open(os.path.join(BACKUP, "MANIFEST.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(meta, fh, indent=2, sort_keys=False)
        fh.write("\n")

    lines = [
        "# What this directory is",
        "",
        "A snapshot of the **manuscript and its build outputs**, taken from commit `%s`" % commit[:8],
        "(%s) on %s." % (meta["commit_subject"], meta["created"]),
        "",
        "It is **not** a second copy of the project. `data_cache/`, `.venv/` and `outputs/` are not",
        "here; the tracked source of truth is git, and this exists only for the two things git cannot",
        "give back: the manuscript as a plain readable tree, and the built PDFs, which are gitignored",
        "and need a pinned tectonic bundle to rebuild (see `docs/CHECKS.md` §2).",
        "",
        "`git` ignores this directory. Nothing here is part of the release, and no number in the",
        "manuscript should ever be sourced from here -- `docs/PROVENANCE.md` is that index.",
        "",
        "## Contents",
        "",
        "| group | files |",
        "|---|---|",
        "| `manuscript/` | %d |" % len(man),
        "| `build/` | %d |" % len(build),
        "",
        "## Rebuild the PDFs",
        "",
        "```",
        meta["rebuild"],
        "```",
        "",
        "## Refresh",
        "",
        "```",
        "python scripts/make_backup.py           # rewrite this snapshot",
        "python scripts/make_backup.py --check   # exit 1 if it is older than HEAD",
        "```",
        "",
        "Machine-readable detail (sizes, hashes, commit, remote): `MANIFEST.json`.",
        "",
    ]
    with open(os.path.join(BACKUP, "MANIFEST.md"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))

    total = sum(f["bytes"] for f in man + build)
    print("backup refreshed at %s" % BACKUP)
    print("  commit  %s  (%s)" % (commit[:8], meta["commit_subject"]))
    print("  files   %d manuscript + %d build" % (len(man), len(build)))
    print("  size    %.2f MB" % (total / 1e6))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
