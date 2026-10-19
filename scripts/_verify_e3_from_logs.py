"""Verify the committed E3 summary against the per-run logs it is supposed to summarise.

Why this exists: `docs/provenance/artifacts/e3_sweep_fixed_summary_p{0,1}.json` is the evidence behind
Table `tab:vjp`, but the 48 per-run JSON files it was built from are not in the repository -- only
their logs are (`docs/provenance/vjp_e3_12seed_th*.log`). An index that cites a summary whose inputs
are absent is exactly the failure `docs/PROVENANCE.md` exists to prevent, so the logs are re-read here
and the summary is recomputed from them, field by field.

What a disagreement means, since it was tracked down: the summary and the logs came from **the same
code on different runtime stacks**, not from different code. The 48 logs are reproduced digit for digit
by the tree at `/root/autodl-tmp/Laniakea-session/` on the old instance under Python 3.10.8 /
torch 2.1.2 / numpy 1.26.3, and that tree differs from this repository in **three docstring lines only**
(`gravity.py` is byte-identical). So a mismatch here is a platform difference of the size
`docs/PROVENANCE.md` §4.7 already documents for this statistic -- individual seeds up to 50 %, medians
up to 30 %, maxima a few per cent. Read a disagreement as "these two files did not come from one stack",
not as "one of them is wrong". The printed table was re-measured at 15 seeds on a single declared stack
(`e3_sweep_postd8_15seed_summary_p{0,1}.json`) precisely so that it has one.

What this does NOT claim: that today's code reproduces those logs bit for bit. It does not -- this
repository is a third stack (Python 3.14 / torch 2.14 locally, 3.12 / torch 2.8 on the run host), and
only the maxima agree to a few per cent. The three amplification maxima are `0.7747107442010578`
(local, the old summary's source), `0.758` (the logs) and `0.757516` (the 15-seed re-run): two agree,
the local one is 2.2 % high.

Usage:  python scripts/_verify_e3_from_logs.py [--logdir docs/provenance] [--tol 1e-2]
"""
import argparse
import glob
import json
import os
import re
import statistics as st
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

NAME = re.compile(r"vjp_e3_12seed_th(?P<th>[\d.]+)_(?P<mode>[a-z]+)_s(?P<seed>\d+)\.log$")
# `   density  0 |  1.63312e+07  5.909e-05 |    1.8160e-05     1.000000 |      8.8324e-05       0.206`
ROW = re.compile(
    r"^\s*(?P<w>flat|density)\s+(?P<p>\d)\s*\|\s*"
    r"(?P<L>[\d.eE+-]+)\s+(?P<relL>[\d.eE+-]+)\s*\|\s*"
    r"(?P<grad>[\d.eE+-]+)\s+(?P<cos>[\d.eE+-]+)\s*\|\s*"
    r"(?P<node>[\d.eE+-]+)\s+(?P<amp>[\d.eE+-]+)\s*$"
)


def stats(vs):
    vs = sorted(vs)
    return {"n": len(vs), "min": vs[0], "median": st.median(vs),
            "mean": st.fmean(vs), "max": vs[-1]}


def parse_log(path):
    """Return {(p): {field: value}} for the density-weighting rows of one run."""
    rows = {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            m = ROW.match(line.rstrip("\n"))
            if not m or m.group("w") != "density":
                continue
            rows[int(m.group("p"))] = {
                "rel_err_L": float(m.group("relL")),
                "grad_rel_err": float(m.group("grad")),
                "grad_cosine": float(m.group("cos")),
                "node_tidal_rel_err_weighted": float(m.group("node")),
                "amplification_vs_weighted": float(m.group("amp")),
            }
    return rows


def close(a, b, rel, abs_):
    if a is None or b is None:
        return False
    return abs(a - b) <= max(abs_, rel * max(abs(a), abs(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logdir", default="docs/provenance")
    ap.add_argument("--tol", type=float, default=1e-2,
                    help="relative tolerance; the logs print 4-5 significant digits. The absolute "
                         "floor is 1e-12 on purpose: an earlier revision used 5e-4, which is larger "
                         "than the gradient errors themselves (~1e-4), so every small quantity "
                         "passed and only the amplification was flagged -- a tolerance bug that "
                         "manufactured a false headline.")
    args = ap.parse_args()

    logs = sorted(glob.glob(os.path.join(REPO, args.logdir, "vjp_e3_12seed_th*_s*.log")))
    print("logs found: %d" % len(logs))
    if not logs:
        return 2

    parsed = {}
    skipped = []
    for path in logs:
        m = NAME.search(os.path.basename(path))
        if not m:
            skipped.append(os.path.basename(path))
            continue
        th = float(m.group("th"))
        mode = m.group("mode")
        rows = parse_log(path)
        if not rows:
            skipped.append(os.path.basename(path))
            continue
        parsed.setdefault((mode, th), []).append((int(m.group("seed")), rows))
    print("groups: %d   runs: %d   unparsed: %d"
          % (len(parsed), sum(len(v) for v in parsed.values()), len(skipped)))
    for s in skipped[:5]:
        print("  unparsed: %s" % s)

    total_checks = 0
    failures = []
    for order, summary_file in ((0, "e3_sweep_fixed_summary_p0.json"),
                                (1, "e3_sweep_fixed_summary_p1.json")):
        sp = os.path.join(REPO, "docs", "provenance", "artifacts", summary_file)
        if not os.path.exists(sp):
            print("\n%s: absent" % summary_file)
            continue
        ref = json.load(open(sp, encoding="utf-8"))
        print("\n== %s (order=%s weighting=%s, n_files=%s) =="
              % (summary_file, ref.get("order"), ref.get("weighting"), ref.get("n_files")))
        refgroups = {(g["opening_mode"], g["theta"]): g for g in ref["groups"]}
        for key, runs in sorted(parsed.items()):
            g = refgroups.get(key)
            if g is None:
                failures.append("%s %s: group missing from the summary" % key)
                continue
            mine = [r[1][order] for r in runs if order in r[1]]
            if not mine:
                continue
            fields = {
                "grad_rel_err": stats([x["grad_rel_err"] for x in mine]),
                "node_tidal_rel_err_weighted": stats([x["node_tidal_rel_err_weighted"] for x in mine]),
                "rel_err_L": stats([x["rel_err_L"] for x in mine]),
                "amplification": stats([x["amplification_vs_weighted"] for x in mine]),
            }
            print("  %-8s th=%.2f  runs=%d (summary says %d)"
                  % (key[0], key[1], len(mine), g.get("n_runs")))
            if len(mine) != g.get("n_runs"):
                failures.append("%s: run count %d vs %d" % (key, len(mine), g.get("n_runs")))
            for field, mine_stats in fields.items():
                theirs = g.get(field, {})
                for stat_name in ("min", "median", "mean", "max"):
                    a, b = mine_stats.get(stat_name), theirs.get(stat_name)
                    if b is None:
                        continue
                    total_checks += 1
                    if not close(a, b, args.tol, 1e-12):
                        failures.append("%s %s %s: logs=%.6g summary=%.6g"
                                        % (key, field, stat_name, a, b))
            # counts that are integers must match exactly
            amp = [x["amplification_vs_weighted"] for x in mine]
            if g.get("amplification", {}).get("n_above_1") is not None:
                total_checks += 1
                if sum(1 for v in amp if v > 1.0) != g["amplification"]["n_above_1"]:
                    failures.append("%s: n_above_1 mismatch" % (key,))
            if g.get("n_blowup") is not None:
                total_checks += 1
                nb = sum(1 for x in mine if x["node_tidal_rel_err_weighted"] > 1.0)
                if nb != g["n_blowup"]:
                    failures.append("%s: n_blowup %d vs %d" % (key, nb, g["n_blowup"]))

    print("\nchecks run: %d   disagreements: %d" % (total_checks, len(failures)))
    for f in failures[:20]:
        print("  MISMATCH %s" % f)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
