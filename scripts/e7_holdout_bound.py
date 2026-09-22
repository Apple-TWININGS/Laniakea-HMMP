#!/usr/bin/env python
"""E7, finished: does the one-order constant survive a holdout?

`scripts/probe_cell_geometry_constant.py` reports, and the repository quotes:

    eps_1 <= C * rho * eps_0,   C = 1 / min K  over the sample
    tidal: C = 5.520, 0 violations in 900 samples
    force: C = 8.897, 0 violations in 900 samples

**That is not a test.** C is `1/min K` taken over the same 900 samples the inequality is then
checked on, so it is the tangent line at the worst sample: it cannot be violated on the fitting set,
by construction. A bound that has only ever been evaluated where it was fitted is a fit wearing a
bound's clothes -- which is the exact failure this project keeps catching elsewhere (the withdrawn
`ratio * theta` constant; the self-certification bar that looked honest at the median).

So this script asks the only question that decides it: **calibrate C on one set of samples and
evaluate the inequality on samples the calibration never saw.** Two splits.

  Fold A -- leave-one-GEOMETRY-out (10 folds). Train on nine geometries, test on the tenth. This is
  the strong test: it asks whether a constant calibrated on some cell geometries transfers to a
  geometry nobody looked at.

  Fold B -- fresh-SEED holdout. The three stochastic families (G5, G6, G8) are drawn again with a
  seed absent from the calibration set; the deterministic families appear on both sides. This asks
  the weaker but more common question: does the constant transfer to another draw of a family we
  have already seen?

For each fold it reports the calibration constant, the held-out minimum K, the factor by which C
must be inflated to cover the held-out data, and the number of held-out violations. The in-sample C
is reported alongside so the difference is explicit rather than implied.

Self-check first, per E7 section 7 pitfall 4 ("calibrate before believing"): the in-sample C and the
sample count must reproduce the committed artifact, or this script is measuring something else.

Usage:
    python scripts/e7_holdout_bound.py --out outputs/e7_holdout_bound.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from probe_cell_geometry_constant import (ALL_GEOMETRIES, DIRECTIONS,  # noqa: E402
                                          cell_K, geometry)

RHOS = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
STOCHASTIC = ("G5_uniform", "G6_bimodal", "G8_heavy_centre")
CALIB_SEEDS = (0, 1)
HOLDOUT_SEED = 2
DEGEN = 1e-12
# the values the repository quotes, from docs/provenance/artifacts/cell_geometry_constant.json
QUOTED = {"tidal": 5.520045356136257, "force": 8.897107215634312}
QUOTED_N = 900


def build_rows(n: int) -> list[dict]:
    rows = []
    for name in ALL_GEOMETRIES:
        seeds = list(CALIB_SEEDS) + [HOLDOUT_SEED] if name in STOCHASTIC else [0]
        for seed in seeds:
            for dname, dvec in DIRECTIONS.items():
                for rho in RHOS:
                    row = cell_K(name, n, seed, rho, 1.0, dvec)
                    row.update(seed=seed, direction=dname)
                    rows.append(row)
    return rows


def finite(rows: list[dict], key: str) -> list[dict]:
    """Same filter as the original sweep: a K built from a zero truncation error is 0/0."""
    return [r for r in rows
            if np.isfinite(r[key]) and r["eps0_tidal"] > DEGEN and r["eps1_tidal"] > DEGEN]


def fit_C(rows: list[dict], key: str) -> tuple[float, dict]:
    worst = min(rows, key=lambda r: r[key])
    return 1.0 / worst[key], worst


def test_C(rows: list[dict], key: str, C: float) -> tuple[int, float, dict]:
    """Violations of eps1 <= C * rho * eps0, plus the smallest held-out K."""
    name = key.split("_")[-1]                      # K_tidal -> tidal
    viol = [r for r in rows
            if r[f"eps1_{name}"] > C * r["rho"] * r[f"eps0_{name}"] * (1.0 + 1e-12)]
    worst = min(rows, key=lambda r: r[key])
    return len(viol), 1.0 / worst[key], worst


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64, help="particles per cell (the sweep's default)")
    ap.add_argument("--out", default="outputs/e7_holdout_bound.json")
    ap.add_argument("--allow-drift", action="store_true",
                    help="do not abort if the in-sample numbers fail to reproduce the artifact")
    args = ap.parse_args()

    print(f"[e7h] building the sample grid (n={args.n}) ...")
    rows = build_rows(args.n)
    print(f"[e7h] {len(rows)} samples over {len(ALL_GEOMETRIES)} geometries, "
          f"{len(DIRECTIONS)} directions, {len(RHOS)} rho values")

    report = {"n": args.n, "n_samples_total": len(rows), "rhos": RHOS,
              "calib_seeds": list(CALIB_SEEDS), "holdout_seed": HOLDOUT_SEED,
              "stochastic_families": list(STOCHASTIC),
              "in_sample": {}, "leave_one_geometry_out": {}, "fresh_seed": {},
              "source_script": "scripts/e7_holdout_bound.py",
              "note": ("C is calibrated on a subset and evaluated on samples the calibration never "
                       "saw. The in-sample block reproduces the number the repository already "
                       "quotes, for comparison only -- it is a fit, not a bound.")}

    # ---- self-check: reproduce the committed artifact before believing anything -------------
    for key in ("K_tidal", "K_force"):
        name = key.split("_")[-1]
        sel = finite(rows, key)
        C, worst = fit_C(sel, key)
        report["in_sample"][name] = {"C": C, "n_samples": len(sel),
                                     "violations": 0, "binding_geometry": worst["geometry"],
                                     "binding_rho": worst["rho"], "K_min": 1.0 / C}
        print(f"[e7h] in-sample {name:>5}: C={C:.4f} over {len(sel)} samples, binding "
              f"{worst['geometry']} rho={worst['rho']}  (artifact quotes {QUOTED[name]:.4f} "
              f"over {QUOTED_N})")
        if not args.allow_drift:
            assert abs(C - QUOTED[name]) < 1e-3, (
                f"in-sample C for {name} is {C:.6f}, the artifact says {QUOTED[name]:.6f}: this "
                f"script is not measuring what the artifact measured, so its holdout result would "
                f"not be about the same quantity")
            assert len(sel) == QUOTED_N, f"expected {QUOTED_N} finite samples, got {len(sel)}"

    # ---- fold A: leave one geometry out ----------------------------------------------------
    print()
    print("[e7h] fold A -- leave one GEOMETRY out (calibrate on 9, test on the 10th)")
    print(f"  {'held-out geometry':>24} | {'tidal C_tr':>10} {'C_test':>8} {'inflate':>8} "
          f"{'viol':>5} | {'force C_tr':>10} {'C_test':>8} {'inflate':>8} {'viol':>5}")
    for name in ALL_GEOMETRIES:
        entry = {"held_out": name}
        cells = []
        for key in ("K_tidal", "K_force"):
            short = key.split("_")[-1]
            tr = finite([r for r in rows if r["geometry"] != name], key)
            te = finite([r for r in rows if r["geometry"] == name], key)
            if not tr or not te:
                entry[short] = {"note": "degenerate: no finite K on one side"}
                cells.append(("--", "--", "--", "--"))
                continue
            C_tr, _ = fit_C(tr, key)
            n_viol, C_te, worst = test_C(te, key, C_tr)
            entry[short] = {"C_train": C_tr, "C_test": C_te, "inflation": C_te / C_tr,
                            "violations": n_viol, "n_test": len(te),
                            "binding_geometry": worst["geometry"], "binding_rho": worst["rho"]}
            cells.append((f"{C_tr:.3f}", f"{C_te:.3f}", f"{C_te / C_tr:.2f}x", f"{n_viol}"))
        report["leave_one_geometry_out"][name] = entry
        print(f"  {name:>24} | {cells[0][0]:>10} {cells[0][1]:>8} {cells[0][2]:>8} {cells[0][3]:>5} "
              f"| {cells[1][0]:>10} {cells[1][1]:>8} {cells[1][2]:>8} {cells[1][3]:>5}")

    # ---- fold B: a fresh draw of the stochastic families -----------------------------------
    print()
    print("[e7h] fold B -- fresh SEED for the stochastic families "
          f"(calibrate on seeds {list(CALIB_SEEDS)}, test on seed {HOLDOUT_SEED})")
    for key in ("K_tidal", "K_force"):
        short = key.split("_")[-1]
        tr = finite([r for r in rows if not (r["geometry"] in STOCHASTIC
                                             and r["seed"] == HOLDOUT_SEED)], key)
        te = finite([r for r in rows if r["geometry"] in STOCHASTIC
                     and r["seed"] == HOLDOUT_SEED], key)
        C_tr, _ = fit_C(tr, key)
        n_viol, C_te, worst = test_C(te, key, C_tr)
        report["fresh_seed"][short] = {"C_train": C_tr, "C_test": C_te,
                                       "inflation": C_te / C_tr, "violations": n_viol,
                                       "n_train": len(tr), "n_test": len(te),
                                       "binding_geometry": worst["geometry"],
                                       "binding_rho": worst["rho"]}
        print(f"  {short:>5}: C_train {C_tr:.4f} on {len(tr)} samples -> "
              f"C_test {C_te:.4f} on {len(te)} unseen draws ({C_te / C_tr:.2f}x inflation), "
              f"violations {n_viol}")

    # ---- the verdict ----------------------------------------------------------------------
    a_viol = sum(v[short]["violations"] for v in report["leave_one_geometry_out"].values()
                 for short in ("tidal", "force") if "violations" in v[short])
    a_folds = sum(1 for v in report["leave_one_geometry_out"].values()
                  for short in ("tidal", "force") if v[short].get("violations", 0) > 0)
    b_viol = sum(report["fresh_seed"][s]["violations"] for s in ("tidal", "force"))
    report["verdict"] = {
        "leave_one_geometry_out_folds_with_violations": a_folds,
        "leave_one_geometry_out_violations": a_viol,
        "fresh_seed_violations": b_viol,
        "worst_inflation": max(
            [v[short]["inflation"] for v in report["leave_one_geometry_out"].values()
             for short in ("tidal", "force") if "inflation" in v[short]]
            + [report["fresh_seed"][s]["inflation"] for s in ("tidal", "force")]),
    }
    print()
    print(f"[e7h] VERDICT: {a_folds} of 20 leave-one-geometry-out folds violate the "
          f"constant calibrated on the other nine; {a_viol} held-out samples in total; "
          f"{b_viol} violations on unseen seeds; worst required inflation "
          f"{report['verdict']['worst_inflation']:.2f}x")
    print("[e7h] the in-sample row above is a fit, not a bound: C = 1/min K over the same samples "
          "the inequality is checked on cannot be violated there.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print(f"[e7h] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
