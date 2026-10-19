"""Recover artifacts from run logs that printed them.

Why this exists: several result scripts print their JSON and then write the same JSON to a file, e.g.

    {
      "n": 2300000, ...
    }
    wrote /root/autodl-tmp/outputs/e4_seed0_fixed_n2300000_q2048.json

So when the JSON file is gone but the log survived, the artifact is not lost -- it is sitting in the
log, byte for byte. Reconstructing it that way is **recovery**, not re-measurement: nothing is
recomputed, so nothing can drift. A re-run is the fallback, and it produces a *new* number, which for a
platform-sensitive statistic is not the same artifact.

The method is only as trustworthy as the check that accompanies it, so `--verify-against` compares a
recovered blob with an artifact that already exists. Four `exact_sampled_*` logs in the archive have
their outputs committed under `docs/provenance/sampled_validation/`, which is what validates the
parser before it is trusted on the ten `e4_seed*` files.

Usage:
    python scripts/recover_from_logs.py --archive <dir> --verify
    python scripts/recover_from_logs.py --archive <dir> --write-outdir outputs
"""
import json
import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WROTE = re.compile(r"wrote\s+(\S+\.json)")

# Logs whose payload should reproduce an artifact that is already committed. If these do not match,
# the parser is wrong and nothing else it produces may be trusted.
VERIFY = [
    ("exact_sampled_n100000_q2048.log", "docs/provenance/sampled_validation/exact_sampled_n100000_q2048.json"),
    ("exact_sampled_n1000000_q2048.log", "docs/provenance/sampled_validation/exact_sampled_n1000000_q2048.json"),
    ("exact_sampled_n2300000_q1024.log", "docs/provenance/sampled_validation/exact_sampled_n2300000_q1024.json"),
    ("exact_sampled_n2300000_q2048.log", "docs/provenance/sampled_validation/exact_sampled_n2300000_q2048.json"),
]


def payload(log_text):
    """Return (json_object, artifact_name) parsed out of a log, or (None, None).

    The JSON is the text before the `wrote ...json` line. Parsing it (rather than slicing to the last
    brace) is what makes a truncated or interleaved log fail loudly instead of yielding half a record.
    """
    m = WROTE.search(log_text)
    if not m:
        return None, None
    name = os.path.basename(m.group(1))
    head = log_text[: m.start()]
    start = head.find("{")
    if start < 0:
        return None, None
    try:
        obj = json.loads(head[start:])
    except ValueError:
        return None, None
    return obj, name


def main():
    if "--archive" not in sys.argv:
        print(__doc__)
        return 2
    archive = sys.argv[sys.argv.index("--archive") + 1]
    outdir = None
    if "--write-outdir" in sys.argv:
        outdir = os.path.join(REPO, sys.argv[sys.argv.index("--write-outdir") + 1])

    failures = 0
    if "--verify" in sys.argv:
        print("== validating the parser against artifacts that already exist ==")
        for logname, committed in VERIFY:
            lp = os.path.join(archive, logname)
            cp = os.path.join(REPO, committed)
            if not os.path.exists(lp) or not os.path.exists(cp):
                print("  SKIP  %s or %s missing" % (logname, committed))
                continue
            obj, name = payload(open(lp, encoding="utf-8", errors="replace").read())
            if obj is None:
                print("  FAIL  %s: no parsed payload" % logname)
                failures += 1
                continue
            ref = json.load(open(cp, encoding="utf-8"))
            same = obj == ref
            print("  %s  %s -> %s" % ("MATCH" if same else "DIFFER", logname, committed))
            if not same:
                failures += 1
                keys = set(obj) | set(ref)
                for k in sorted(keys):
                    if obj.get(k) != ref.get(k):
                        print("        %-22s log=%r committed=%r" % (k, obj.get(k), ref.get(k)))
        print("  parser validated: %s\n" % ("yes" if failures == 0 else "NO -- do not trust the rest"))

    recovered = 0
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        print("== recovering from every log that printed its payload ==")
        for fn in sorted(os.listdir(archive)):
            if not fn.endswith(".log"):
                continue
            obj, name = payload(open(os.path.join(archive, fn), encoding="utf-8", errors="replace").read())
            if obj is None:
                continue
            dest = os.path.join(outdir, name)
            with open(dest, "w", encoding="utf-8", newline="\n") as fh:
                json.dump(obj, fh, indent=2)
                fh.write("\n")
            recovered += 1
            print("  %-52s <- %s" % (name, fn))
        print("  recovered %d artifact(s) into %s" % (recovered, outdir))
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
