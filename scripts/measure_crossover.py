#!/usr/bin/env python
"""Where does the Barnes--Hut operator overtake the exact pairwise sum?

The paper says three times that it *brackets* this crossover without measuring it: at N=2000 the
tree is still the slower method, and the brute-force reference in the scaling harness is abandoned
past N=3000. A referee is entitled to ask where the two meet, and `README.md` calls it the one
scientific item still open.

This measures it directly, with three series on one control:

  (a) full-field tree    -- the complete operator (near leaves + truncated far field) for all N nodes
  (b) full-field exact   -- the brute-force O(N^2) sum for all N nodes, chunked so memory stays flat
  (c) sampled exact      -- the same brute-force sum at Q query nodes, i.e. O(Q*N)

(c) is the point the paper actually turns on. Its at-scale validation is possible at 2.3M and 16.7M
*only* because the reference is sampled, so the interesting crossing is not just (a) vs (b): it is
where (c) pulls away from (b) and makes the full reference pointless. Both crossings are reported.

Fairness rules, so the comparison means something:

  * both sides produce a FORCE for every node, in float32, on the same device, on the same cloud;
  * the cloud, the k-NN graph and the tree are built OUTSIDE the timer on both sides;
  * the same warm-up and repeat policy is applied per series and recorded per point;
  * (b) is chunked over queries, which bounds memory but not the arithmetic -- it stays O(N^2).

Usage:
    python scripts/measure_crossover.py --out outputs/crossover.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from laniakea_hmmp.data.graph import construct_cosmic_graph          # noqa: E402
from laniakea_hmmp.data.synthetic import generate_particle_cloud     # noqa: E402
from laniakea_hmmp.train.trainer import TrainConfig, _make_model     # noqa: E402

DEFAULT_SIZES = [2000, 4000, 6000, 8000, 10000, 14000, 20000, 28000]


def exact_force_chunked(pos, mass, eps, chunk):
    """Pairwise force for every node, chunked over the SOURCE rows (force-only, float32).

    Same arithmetic as `barnes_hut.exact_force`, which cannot be used here: that one materialises
    (N, N, 3) and would need ~10 GB at the sizes that bracket the crossing.
    """
    n = pos.shape[0]
    out = torch.empty(n, 3, dtype=pos.dtype)
    for a in range(0, n, chunk):
        b = min(a + chunk, n)
        d = pos.unsqueeze(0) - pos[a:b].unsqueeze(1)
        r2 = (d * d).sum(-1) + eps ** 2
        r2[torch.arange(b - a), torch.arange(a, b)] = float("inf")     # exclude self
        out[a:b] = (mass.unsqueeze(0).unsqueeze(-1) * d * (r2.rsqrt() ** 3).unsqueeze(-1)).sum(1)
    return out


def exact_force_query(pos, mass, qsel, eps, chunk=4096):
    """Exact force at a SAMPLE of nodes only: O(Q*N), the reference the paper uses at scale.

    Chunked over queries and over sources, so the transient is O(chunk x source-chunk) rather than
    O(Q*N): this is what makes the same reference affordable at 2.3M and 16.7M.
    """
    n = pos.shape[0]
    out = torch.empty(qsel.numel(), 3, dtype=pos.dtype)
    src_step = max(1, int(2.0e7 // max(qsel.numel(), 1)))
    for a in range(0, qsel.numel(), chunk):
        q = qsel[a:a + chunk]
        acc = torch.zeros(q.numel(), 3, dtype=pos.dtype)
        for c in range(0, n, src_step):
            e = min(c + src_step, n)
            d = pos[c:e].unsqueeze(0) - pos[q].unsqueeze(1)          # (q, e-c, 3)
            r2 = (d * d).sum(-1) + eps ** 2
            same = (q.unsqueeze(1) >= c) & (q.unsqueeze(1) < e)      # exclude the self term
            if same.any():
                rows = torch.nonzero(same, as_tuple=False)[:, 0]
                r2[rows, q[rows] - c] = float("inf")
            acc += (mass[c:e].unsqueeze(0).unsqueeze(-1)
                    * d * (r2.rsqrt() ** 3).unsqueeze(-1)).sum(1)
        out[a:a + chunk] = acc
    return out


def timeit(fn, warmup, repeats, device):
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return {"median": float(np.median(ts)), "min": ts[0], "max": ts[-1], "all": ts}


def crossing(sizes, a, b):
    """First N at which series `a` changes from faster to slower than `b`.

    Returns the log-N interpolation of the sign change of ``a - b``. Direction-agnostic on purpose:
    the first version of this function only detected one sign of the transition, so it reported
    "never crosses" for a ladder that had visibly crossed (exact/tree went 0.87 -> 1.03 between
    N=6000 and N=8000). A helper that can only answer one of the two questions is worse than none.
    """
    for i in range(1, len(sizes)):
        d0, d1 = a[i - 1] - b[i - 1], a[i] - b[i]
        if d0 == 0:
            return float(sizes[i - 1])
        if (d0 < 0) != (d1 < 0) and d1 != 0:
            f = d0 / (d0 - d1)
            log_n = np.log(sizes[i - 1]) + f * (np.log(sizes[i]) - np.log(sizes[i - 1]))
            return float(np.exp(log_n))
    return None


def bracket(sizes, a, b):
    """The (N_lo, N_hi) pair the crossing lies between, whether or not it was interpolated."""
    for i in range(1, len(sizes)):
        if (a[i - 1] - b[i - 1] < 0) != (a[i] - b[i] < 0):
            return [sizes[i - 1], sizes[i]]
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--n-query", type=int, default=2048,
                    help="query sample size for the sampled-query reference series")
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--tree-repeats", type=int, default=5)
    ap.add_argument("--exact-repeats", type=int, default=2)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--out", default="outputs/crossover.json")
    args = ap.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(0)
    print(f"[crossover] device={device}  theta={args.theta}  Q={args.n_query}")
    print(f"[crossover] sizes={args.sizes}")
    print()

    rows = []
    for n in args.sizes:
        parts = generate_particle_cloud(n_particles=n, grid_n=32, seed=0)
        graph = construct_cosmic_graph(parts, k=8)
        data = {k: v.to(device) for k, v in graph.items() if isinstance(v, torch.Tensor)}
        pos, mass = data["pos"], data["mass"]
        center = pos.mean(0).detach()
        size = float((pos.max(0).values - pos.min(0).values).max().item()) * 1.05

        model = _make_model(TrainConfig(model="hmmp", n_particles=1000, epochs=1)).to(device)
        model.eval()
        x, ei = data["x"], data["edge_index"]

        with torch.no_grad():
            t_tree = timeit(lambda: model(pos, mass, x, ei, center, size),
                            args.warmup, args.tree_repeats, device)
            t_exact = timeit(lambda: exact_force_chunked(pos, mass, args.softening, args.chunk),
                             args.warmup, args.exact_repeats, device)
            rng = np.random.default_rng(0)
            q = torch.from_numpy(np.sort(rng.choice(n, size=min(args.n_query, n), replace=False)))
            t_samp = timeit(lambda: exact_force_query(pos, mass, q, args.softening),
                            args.warmup, args.exact_repeats, device)

        rows.append({"n": n,
                     "tree_s": t_tree["median"], "tree_min_s": t_tree["min"],
                     "exact_s": t_exact["median"], "exact_min_s": t_exact["min"],
                     "sampled_s": t_samp["median"], "sampled_min_s": t_samp["min"],
                     "tree_repeats": args.tree_repeats, "exact_repeats": args.exact_repeats,
                     "ratio_exact_over_tree": t_exact["median"] / t_tree["median"],
                     "ratio_full_over_sampled": t_exact["median"] / t_samp["median"]})
        print(f"  N={n:>7}  tree={t_tree['median']:8.4f}s  exact={t_exact['median']:9.4f}s  "
              f"sampled(Q={q.numel()})={t_samp['median']:8.4f}s   "
              f"exact/tree={rows[-1]['ratio_exact_over_tree']:6.2f}  "
              f"full/sampled={rows[-1]['ratio_full_over_sampled']:7.1f}", flush=True)

    sizes = [r["n"] for r in rows]
    tree = np.array([r["tree_s"] for r in rows])
    ex = np.array([r["exact_s"] for r in rows])
    sa = np.array([r["sampled_s"] for r in rows])
    tree_m = np.array([r["tree_min_s"] for r in rows])
    ex_m = np.array([r["exact_min_s"] for r in rows])
    sa_m = np.array([r["sampled_min_s"] for r in rows])
    c_tvse = crossing(sizes, ex, tree)        # exact becomes slower than tree -> the tree pays off
    c_fvss = crossing(sizes, ex, sa)          # the full reference becomes slower than the sample
    b_tvse = bracket(sizes, ex, tree)
    b_fvss = bracket(sizes, ex, sa)
    b_tvse_m = bracket(sizes, ex_m, tree_m)
    b_fvss_m = bracket(sizes, ex_m, sa_m)
    print()
    print(f"[crossover] tree pays for itself (exact/tree = 1) at N ~ {c_tvse:,.0f} "
          f"(median times); bracket [{b_tvse[0]:,}, {b_tvse[1]:,}]" if c_tvse else
          "[crossover] tree never overtakes the full exact sum in this range")
    print(f"[crossover] same test on best-of-N times: bracket "
          f"[{b_tvse_m[0]:,}, {b_tvse_m[1]:,}]")
    print(f"[crossover] the sampled reference becomes the cheaper one at N ~ {c_fvss:,.0f}; "
          f"bracket [{b_fvss[0]:,}, {b_fvss[1]:,}] (best-of-N: [{b_fvss_m[0]:,}, {b_fvss_m[1]:,}])")
    print(f"[crossover] the full reference becomes {ex[-1]/sa[-1]:.0f}x the sampled one at "
          f"N={sizes[-1]:,}"
          + (f"; it overtakes it at N ~ {c_fvss:,.0f}" if c_fvss else ""))

    out = {
        "config": {"theta": args.theta, "n_query": args.n_query, "softening": args.softening,
                   "chunk": args.chunk, "device": str(device),
                   "tree_repeats": args.tree_repeats, "exact_repeats": args.exact_repeats,
                   "warmup": args.warmup,
                   "sizes": sizes,
                   "cloud": "synthetic lognormal, grid_n=32, seed=0 (the scaling harness family)"},
        "series": {"tree_full_field_s": tree.tolist(),
                   "exact_full_field_s": ex.tolist(),
                   "exact_sampled_reference_s": sa.tolist()},
        "crossing_tree_vs_exact": c_tvse,
        "crossing_full_vs_sampled_reference": c_fvss,
        "bracket_tree_vs_exact": b_tvse,
        "bracket_full_vs_sampled_reference": b_fvss,
        "bracket_tree_vs_exact_best_of_n": b_tvse_m,
        "bracket_full_vs_sampled_reference_best_of_n": b_fvss_m,
        "rows": rows,
        "host": {"platform": platform.platform(), "processor": platform.processor(),
                 "python": sys.version.split()[0], "torch": torch.__version__},
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)
    print(f"[crossover] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
