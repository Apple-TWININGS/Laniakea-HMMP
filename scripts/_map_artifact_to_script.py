"""Map an artifact filename to the script that writes it.

Provenance repair needs this constantly: PROVENANCE.md names an artifact, the artifact is missing,
and the first question is always "what produces it?". Grepping by hand is how a wrong script gets
picked, so this answers it mechanically and shows the surrounding evidence.

Usage:
    python scripts/_map_artifact_to_script.py outputs/selfcertify_surplus.json [more...]
    python scripts/_map_artifact_to_script.py --from-provenance   # every unresolved path
Exit 0 if every queried name had a producer candidate, 1 otherwise.
"""
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(REPO, "scripts")


def producers(basename):
    """Scripts whose text contains the basename, with the matching lines as evidence."""
    stem = os.path.basename(basename)
    hits = []
    for fn in sorted(os.listdir(SCRIPTS)):
        if not fn.endswith(".py"):
            continue
        path = os.path.join(SCRIPTS, fn)
        try:
            text = open(path, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        if stem not in text:
            continue
        lines = [ln.strip() for ln in text.splitlines() if stem in ln]
        hits.append((fn, lines[:3]))
    return hits


def unresolved_from_provenance():
    """Reuse the checker rather than duplicating its parsing."""
    proc = subprocess.run(
        [sys.executable, os.path.join(SCRIPTS, "_check_provenance_paths.py")],
        capture_output=True, text=True, cwd=REPO,
    )
    out = []
    for line in proc.stdout.splitlines():
        m = re.match(r"\s+line \d+\s+(\S+)", line)
        if m:
            out.append(m.group(1))
    return out


def main():
    args = sys.argv[1:]
    if args[:1] == ["--from-provenance"]:
        targets = unresolved_from_provenance()
        print("unresolved paths reported by _check_provenance_paths.py: %d\n" % len(targets))
    else:
        targets = args
    missing = 0
    for t in targets:
        hits = producers(t)
        print("== %s" % t)
        if not hits:
            # A glob or brace pattern never appears literally; say so instead of implying a gap.
            print("   no script contains this filename verbatim"
                  " (glob/brace patterns and logs usually fall here)")
            missing += 1
            continue
        for fn, lines in hits:
            print("   %s" % fn)
            for ln in lines:
                print("       %s" % (ln[:140] + ("..." if len(ln) > 140 else "")))
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
