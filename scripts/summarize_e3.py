#!/usr/bin/env python
"""Summarise a set of E3 (VJP / adjoint gradient-error) artifacts into one table.

The per-run artifacts are single JSON files written by ``scripts/eval_vjp_error.py``
(one per seed / theta / opening criterion). This collects a directory of them and reports
the distribution rather than a single draw, because the centre-of-mass acceptance test at
large theta fails *intermittently*: a query node that lands on (or beside) the centre of mass
of an admitted far cell sees ``r -> 0`` and a spurious ``1/r^3``. A one-seed number therefore
says nothing about whether the criterion is safe.

Reported per (opening_mode, theta) group:
  * ``grad_rel_err``            -- ||g_hat - g_exact|| / ||g_exact||, the quantity a
                                   field-level reconstruction actually inherits
  * ``grad_cosine``             -- direction agreement; < 1 means the descent direction is wrong
  * ``amplification``           -- grad_rel_err / (||T||^2-weighted per-node tidal rel err),
                                   the same-order ratio. < 1 = the VJP contracts the per-node
                                   errors; > 1 = they add coherently
  * ``node_tidal_rel_err_w``    -- the operator's per-node tidal error at the same order
  * ``rel_err_L``               -- error in the scalar itself; blows up when a far cell is
                                   admitted at ~zero separation
  * ``n_blowup``               -- runs whose per-node weighted tidal error exceeds --blowup

Usage:
    python scripts/summarize_e3.py --dir outputs/e3_sweep --out outputs/e3_sweep_summary.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import statistics as st


def _stats(values: list[float]) -> dict:
    if not values:
        return {}
    vs = sorted(values)
    return {
        "n": len(vs),
        "min": vs[0],
        "median": st.median(vs),
        "mean": st.fmean(vs),
        "max": vs[-1],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="directory of eval_vjp_error.py JSON artifacts")
    ap.add_argument("--order", type=int, default=0, help="multipole order p to summarise")
    ap.add_argument("--weighting", default="density", choices=["flat", "density"])
    ap.add_argument("--blowup", type=float, default=1e0,
                    help="a run counts as a blow-up if its ||T||^2-weighted per-node tidal "
                         "relative error exceeds this")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*.json")))
    groups: dict[tuple, list[dict]] = {}
    for path in files:
        with open(path, encoding="utf-8") as fh:
            doc = json.load(fh)
        key = (doc.get("opening_mode", "center"), doc.get("theta"))
        for row in doc["rows"]:
            if row["p"] != args.order or row["weighting"] != args.weighting:
                continue
            entry = dict(row)
            entry["_n"] = doc.get("n")
            entry["_n_query"] = doc.get("n_query")
            entry["_seed"] = doc.get("seed")
            entry["_file"] = os.path.basename(path)
            groups.setdefault(key, []).append(entry)

    out: dict = {
        "order": args.order,
        "weighting": args.weighting,
        "blowup_threshold": args.blowup,
        "n_files": len(files),
        "groups": [],
    }

    header = (f"{'mode':>8} {'theta':>6} {'runs':>5} | {'grad_err median':>16} {'max':>10} | "
              f"{'cos min':>8} | {'amp median':>11} {'amp max':>9} {'amp>1':>6} | "
              f"{'node_err median':>16} {'max':>10} | {'blowups':>8}")
    print(header)
    print("-" * len(header))

    for (mode, theta) in sorted(groups, key=lambda k: (k[0], k[1] if k[1] is not None else -1)):
        rows = groups[(mode, theta)]
        ge = [r["grad_rel_err"] for r in rows]
        co = [r["grad_cosine"] for r in rows]
        am = [r["amplification_vs_weighted"] for r in rows]
        ne = [r["node_tidal_rel_err_weighted"] for r in rows]
        le = [r["rel_err_L"] for r in rows]
        n_blow = sum(1 for v in ne if v > args.blowup)
        n_amp_gt1 = sum(1 for v in am if v > 1.0)

        g = {
            "opening_mode": mode,
            "theta": theta,
            "n_runs": len(rows),
            "grad_rel_err": _stats(ge),
            "grad_cosine": {"min": min(co), "median": st.median(co), "max": max(co)},
            "amplification": dict(_stats(am), n_above_1=n_amp_gt1,
                                  frac_above_1=n_amp_gt1 / len(am)),
            "node_tidal_rel_err_weighted": _stats(ne),
            "rel_err_L": _stats(le),
            "n_blowup": n_blow,
            "frac_blowup": n_blow / len(rows),
            "seeds": [r["_seed"] for r in rows],
        }
        out["groups"].append(g)

        print(f"{mode:>8} {theta:>6} {len(rows):>5} | "
              f"{st.median(ge):>16.4e} {max(ge):>10.3e} | {min(co):>8.6f} | "
              f"{st.median(am):>11.3f} {max(am):>9.3f} {n_amp_gt1:>6} | "
              f"{st.median(ne):>16.4e} {max(ne):>10.3e} | {n_blow:>8}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
