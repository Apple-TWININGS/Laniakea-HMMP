#!/usr/bin/env python
"""D2 -- where, if anywhere, does the acceptance criterion fail on dynamically hard scenes?

Rationale
---------
The theta=0.70 blow-up that earlier drafts reported was defect D8 (``docs/PROVENANCE.md``, section 3.5),
not a property of Barnes-Hut: with the octree geometry corrected there is no collapse on the random
lognormal clouds the project had been using. But random clouds are *easy* configurations. A
centre-of-mass acceptance test needs a cell whose mass is poorly separated from the query particle,
and that is a property of the scene: deep, unequal central wells and close encounters are the worst
case, and those are exactly what Lumyn's physical presets provide.

This sweeps theta well past the classical theta < 1/sqrt(3) ~ 0.577 safety line, on five scenes, for
all three implemented criteria, and reports the force and tidal error against the brute-force
reference. It answers two questions:

  1. Is the corrected operator safe at every theta a user would plausibly run?
  2. Does the onset move with scene hardness? If it does not move at all, the failure-mode line is a
     curiosity; if it moves down into the operating range, it is a practical statement.

Usage:
    python scripts/d2_scene_threshold_sweep.py --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(os.path.dirname(_HERE), "src"))

from exact_nbody_sampled import exact_field, tree_field  # noqa: E402

from laniakea_hmmp.models.barnes_hut import BarnesHutTree  # noqa: E402

REPO = os.path.dirname(_HERE)
CACHE = os.path.join(REPO, "data_cache")

SCENES = {
    "synthetic_lognormal": "synthetic_n200000.npz",
    "lumyn_binary_star": "lumyn_binary_star.npz",
    "lumyn_globular_cluster": "lumyn_globular_cluster.npz",
    "lumyn_spiral_galaxy": "lumyn_spiral_galaxy.npz",
    "lumyn_galaxy_collision": "lumyn_galaxy_collision.npz",
}
THETAS = (0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2)
CRITERIA = ("com", "center", "surface")


def hardness(pos_np: np.ndarray, mass_np: np.ndarray, cap: int = 4000) -> dict:
    """Cheap descriptors of how exposed a scene is to a centre-of-mass acceptance test.

    The minimum-separation term needs pairwise distances, so it is estimated on a random subsample
    (``cap`` points); the other terms are exact. A cap of a few thousand is ample for a minimum.
    """
    span = float(np.max(pos_np.max(0) - pos_np.min(0)))
    n = pos_np.shape[0]
    if n > cap:
        idx = np.random.default_rng(0).choice(n, size=cap, replace=False)
        sub = pos_np[idx]
    else:
        sub = pos_np
    d = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=-1)
    np.fill_diagonal(d, np.inf)
    return {
        "n": int(n),
        "span": span,
        "mass_max_share": float(mass_np.max() / mass_np.sum()),
        "mass_std": float(mass_np.std()),
        "min_sep_frac_of_span": float(d.min() / max(span, 1e-30)),
        "min_sep_on_subsample": int(sub.shape[0]),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-query", type=int, default=256)
    ap.add_argument("--max-leaf", type=int, default=16)
    ap.add_argument("--max-depth", type=int, default=20)
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--scenes", nargs="+", default=list(SCENES))
    ap.add_argument("--out", default="outputs/d2_scene_threshold_sweep.json")
    args = ap.parse_args()

    rows = []
    print(f"{'scene':>24} {'hardness':>34} | {'theta':>5} {'crit':>8} "
          f"{'force':>10} {'cos':>9} {'tidal':>10} {'far':>9}")
    print("-" * 118)

    for scene in args.scenes:
        path = os.path.join(CACHE, SCENES[scene])
        if not os.path.exists(path):
            print(f"{scene:>24}  (missing {os.path.basename(path)} -- run make_lumyn_scene_npz.py)")
            continue
        d = np.load(path)
        pos_np = d["pos"].astype(np.float32)
        mass_np = d["mass"].astype(np.float32)
        pos = torch.from_numpy(pos_np)
        mass = torch.from_numpy(mass_np)
        n = pos.shape[0]
        h = hardness(pos_np, mass_np)
        htxt = (f"span={h['span']:.3g} maxshare={h['mass_max_share']:.3f} "
                f"minsep={h['min_sep_frac_of_span']:.1e}")

        # One tree per scene: the geometry is fixed, only theta and the criterion vary.
        tree = BarnesHutTree(pos, max_leaf=args.max_leaf, max_depth=args.max_depth)
        moments = tree.moments(mass)

        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            qsel = torch.from_numpy(np.sort(rng.choice(n, size=min(args.n_query, n), replace=False)))
            fe, te = exact_field(pos, mass, qsel, args.softening, 256)
            for th in THETAS:
                for crit in CRITERIA:
                    fa, ta, nf, nn = tree_field(tree, moments, pos, mass, qsel, th, False,
                                                opening_mode=crit)
                    fr = float((fa - fe).norm() / fe.norm().clamp_min(1e-30))
                    tr = float(((ta - te).flatten(1).norm(dim=-1) /
                                te.flatten(1).norm(dim=-1).clamp_min(1e-30)).mean())
                    cos = float(torch.nn.functional.cosine_similarity(fa.flatten(), fe.flatten(),
                                                                     dim=0))
                    rows.append({"scene": scene, "seed": seed, "theta": th, "criterion": crit,
                                 "force_rel": fr, "tidal_rel": tr, "cos": cos,
                                 "far": int(nf), "near": int(nn),
                                 **{("h_" + k): v for k, v in h.items() if k != "n"},
                                 "h_n": h["n"]})
                    flag = "  <== FAIL" if (tr > 1.0 or cos < 0.9 or fr > 1.0) else ""
                    if seed == args.seeds[0]:
                        print(f"{scene:>24} {htxt:>34} | {th:>5} {crit:>8} "
                              f"{fr:>10.3e} {cos:>9.5f} {tr:>10.3e} {nf:>9}{flag}")
        print()

    # ---- summary: worst case per (scene, criterion) and first failing theta -----------
    print("=" * 100)
    print("Verdicts")
    print("=" * 100)
    summary = []
    for scene in dict.fromkeys(r["scene"] for r in rows):
        for crit in CRITERIA:
            sub = [r for r in rows if r["scene"] == scene and r["criterion"] == crit]
            if not sub:
                continue
            worst = max(sub, key=lambda r: r["tidal_rel"])
            fails = sorted({r["theta"] for r in sub if r["tidal_rel"] > 1.0 or r["cos"] < 0.9})
            summary.append({"scene": scene, "criterion": crit,
                            "worst_tidal": worst["tidal_rel"], "worst_theta": worst["theta"],
                            "worst_cos": min(r["cos"] for r in sub),
                            "first_failing_theta": fails[0] if fails else None})
    print(f"{'scene':>24} {'crit':>8} {'worst tidal':>12} {'at theta':>9} {'min cos':>9} "
          f"{'first fail theta':>17}")
    for s in summary:
        ff = s["first_failing_theta"] if s["first_failing_theta"] is not None else "none up to 1.20"
        print(f"{s['scene']:>24} {s['criterion']:>8} {s['worst_tidal']:>12.3e} "
              f"{s['worst_theta']:>9} {s['worst_cos']:>9.5f} {str(ff):>17}")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"thetas": list(THETAS), "criteria": list(CRITERIA),
                   "seeds": args.seeds, "rows": rows, "summary": summary}, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
