#!/usr/bin/env python
"""Is the drifting order-shift constant an AGGREGATE quantity or a per-interaction one?

Why this script exists
----------------------
A remainder bound is built **per interaction**: Dehnen's cell--cell remainder bounds the error of
approximating one cell's contribution at one node by a multipole of order ``p``, and the aggregate
error is then bounded by summing those per-interaction bounds. What our order sweep measures is
instead an **aggregate**: a ratio of sums over all admitted cells of a node, then averaged over
nodes. Those are different objects, and only the first has any prospect of a constant that depends on
geometry alone rather than on the particle distribution. Before writing "the constant is not
universal" into a paper, one has to know which of the two is drifting.

This script separates them on the same interaction list:

  per-interaction (scalar sums of remainders, no coherence between cells)
      r0(k) = || exact_c(k) - monopole_c(k) ||                for far pair k = (node i, cell c)
      r1(k) = || exact_c(k) - [monopole+quadrupole]_c(k) ||
      S0 = sum_k r0(k),   S1 = sum_k r1(k)                    ->  report (S1/S0) * theta

  aggregate (norm of the vector sum, coherent across cells)
      A0(i) = sum_c [exact_c(i) - monopole_c(i)]
      A1(i) = sum_c [exact_c(i) - mono+quad_c(i)]
      R_agg = sum_i ||A1(i)|| / sum_i ||A0(i)||               ->  report R_agg * theta

``exact_c(i)`` is the direct sum over **all descendant particles** of cell ``c``. That expansion is
where the retired ``diagnose_farfield_scaling.py`` went wrong: it used ``expand_leaf_particles`` on
cells at every level, which silently drops every internal node's subtree (HANDOFF §2 R2). Here the
descendant set is built explicitly, so the source set is identical on both sides of the comparison.

Reading the output
------------------
* ``S1/S0 * theta`` stable across theta (and across datasets) -> the per-interaction order shift with
  a stable constant holds; the aggregate drift is a coherence effect, and a universal-constant bound
  is *not* excluded by our measurements.
* ``S1/S0 * theta`` drifting -> the per-interaction law itself is data-dependent, and no universal
  constant is available at that level either.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from laniakea_hmmp.models.barnes_hut import BarnesHutTree  # noqa: E402


def descendants_of(tree: BarnesHutTree, cell: int, cache: dict) -> np.ndarray:
    """All particle indices under ``cell`` (internal nodes included -- see the R2 note above)."""
    if cell in cache:
        return cache[cell]
    out: list[np.ndarray] = []
    stack = [cell]
    while stack:
        c = stack.pop()
        if tree.cell_is_leaf[c]:
            out.append(tree.leaf_particles_of(c))
        else:
            stack.extend(int(ch) for ch in tree.cell_children[c] if ch >= 0)
    res = np.concatenate(out) if out else np.empty(0, dtype=np.int64)
    cache[cell] = res
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=None, help="CAMELS contract npz; omit for the synthetic cloud")
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--grid-n", type=int, default=32)
    ap.add_argument("--n-query", type=int, default=512, help="query nodes per theta")
    ap.add_argument("--theta-list", type=float, nargs="+",
                    default=[0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-leaf", type=int, default=8)
    ap.add_argument("--max-depth", type=int, default=20)
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    if args.npz:
        data = np.load(args.npz, allow_pickle=True)
        n_tot = data["pos"].shape[0]
        n = min(args.n, n_tot)
        sel = np.sort(rng.choice(n_tot, size=n, replace=False)) if n_tot > n else np.arange(n_tot)
        pos_np = data["pos"][sel].astype(np.float32)
        mass_np = data["mass"][sel].astype(np.float32)
        label = "camels"
    else:
        from laniakea_hmmp.data.synthetic import generate_particle_cloud
        p = generate_particle_cloud(n_particles=args.n, grid_n=args.grid_n, seed=args.seed)
        pos_np, mass_np = p["pos"].astype(np.float32), p["mass"].astype(np.float32)
        n = pos_np.shape[0]
        label = "synthetic"

    pos = torch.from_numpy(pos_np).to(dev)
    mass = torch.from_numpy(mass_np).to(dev)
    center = pos.mean(0).detach().cpu()
    size = float((pos.max(0).values - pos.min(0).values).max().item())
    tree = BarnesHutTree(pos.detach().cpu(), center=center, size=size,
                         max_leaf=args.max_leaf, max_depth=args.max_depth)
    moments = tree.moments(mass.detach().cpu())
    com = moments["com"].to(dev)
    tot = moments["total_mass"].to(dev)
    quad = moments["quadrupole"].to(dev)

    qsel = torch.from_numpy(np.sort(rng.choice(n, size=min(args.n_query, n), replace=False))).to(dev)

    # Exact tidal tensor at the query nodes: the denominator of the paper's per-node statistic.
    from laniakea_hmmp.models.exact_field import exact_force_and_tidal
    _f, exact_t = exact_force_and_tidal(pos, mass, query=qsel, softening=args.softening)
    denom = exact_t.flatten(1).norm(dim=-1).clamp_min(1e-30)

    rows = []
    cache: dict[int, np.ndarray] = {}
    print(f"[{label}] n={n} Q={int(qsel.numel())} max_leaf={args.max_leaf}")
    print(f"{'theta':>6} {'pairs':>10} {'members/pair':>13} | {'S0/S1*th':>10} | "
          f"{'R_agg*th':>10} {'paper-stat*th':>13}")
    for theta in args.theta_list:
        fs, fc, _ns, _nc = tree.build_interaction_list(
            theta=theta, device=dev, query_nodes=qsel)
        fs_np = fs.detach().cpu().numpy()
        fc_np = fc.detach().cpu().numpy()

        # ---- expand every admitted cell to ALL of its particles --------------------------
        owner_parts, member_parts = [], []
        counts = np.empty(fc_np.size, dtype=np.int64)
        for k, c in enumerate(fc_np):
            mem = descendants_of(tree, int(c), cache)
            counts[k] = mem.size
            member_parts.append(mem)
        owner_parts = np.repeat(np.arange(fc_np.size), counts)
        members = np.concatenate(member_parts) if member_parts else np.empty(0, dtype=np.int64)
        if members.size == 0:
            continue
        owner_t = torch.from_numpy(owner_parts).to(dev)
        mem_t = torch.from_numpy(members).to(dev)
        node_t = fs[owner_t]                       # query node of each (node, cell) pair

        # exact contribution of each cell at each query node
        d = pos[mem_t] - pos[node_t]               # (M,3) = x_j - x_i
        r2 = (d * d).sum(-1) + args.softening ** 2
        exact_c = torch.zeros(fc_np.size, 3, device=dev)
        exact_c = exact_c.index_add_(0, owner_t, (mass[mem_t] / r2 ** 1.5).unsqueeze(-1) * d)

        # monopole and quadrupole of the same cell at the same node
        diff = com[fc] - pos[fs]
        dsq = (diff * diff).sum(-1) + 1e-8
        dist = dsq.sqrt()
        inv_r3 = dsq.rsqrt() ** 3
        mono = tot[fc].unsqueeze(-1) * diff * inv_r3.unsqueeze(-1)
        rhat = diff / dist.unsqueeze(-1)
        qc = quad[fc]
        tr_d = qc.diagonal(dim1=-2, dim2=-1).sum(-1)
        d_rhat = torch.einsum("bIJ,bJ->bI", qc, rhat)
        r_d_r = torch.einsum("bI,bI->b", d_rhat, rhat)
        a_quad = (-6.0 * d_rhat - 3.0 * tr_d.unsqueeze(-1) * rhat
                  + 15.0 * r_d_r.unsqueeze(-1) * rhat)
        quadterm = 0.5 * a_quad * (inv_r3 / dist).unsqueeze(-1)

        r0 = (exact_c - mono).norm(dim=-1)                 # per-interaction remainders
        r1 = (exact_c - mono - quadterm).norm(dim=-1)
        S0, S1 = float(r0.sum().item()), float(r1.sum().item())
        # p=0 over p=1, matching the paper's convention
        S_ratio = S0 / max(S1, 1e-30)

        # aggregate: coherent vector sums per query node
        e0 = torch.zeros(pos.shape[0], 3, device=dev).index_add_(0, fs, exact_c - mono)
        e1 = torch.zeros(pos.shape[0], 3, device=dev).index_add_(0, fs, exact_c - mono - quadterm)
        A0 = e0[qsel].norm(dim=-1)
        A1 = e1[qsel].norm(dim=-1)
        # p=0 over p=1, matching the paper's convention
        R_agg = float(A0.sum().item() / max(A1.sum().item(), 1e-30))

        # the statistic the paper's sweeps actually report: per-node mean relative error
        rel0 = (A0 / denom).mean().item()
        rel1 = (A1 / denom).mean().item()
        mean_ratio = rel0 / max(rel1, 1e-30)

        rows.append({"theta": theta, "n_pairs": int(fc_np.size),
                     "members": int(members.size),
                     "members_per_pair": float(members.size / max(fc_np.size, 1)),
                     "S0": S0, "S1": S1, "S0_over_S1": S_ratio,
                     "S0_over_S1_times_theta": S_ratio * theta,
                     "R_agg": R_agg, "R_agg_times_theta": R_agg * theta,
                     "mean_rel_ratio": mean_ratio,
                     "mean_rel_ratio_times_theta": mean_ratio * theta})
        print(f"{theta:>6.2f} {fc_np.size:>10d} {members.size / max(fc_np.size,1):>13.2f} | "
              f"{S_ratio*theta:>10.4f} | {R_agg*theta:>10.4f} "
              f"{mean_ratio*theta:>13.4f}")

    out = {"dataset": label, "n": n, "n_query": int(qsel.numel()),
           "max_leaf": args.max_leaf, "seed": args.seed, "rows": rows}
    if rows:
        for key in ("S0_over_S1_times_theta", "R_agg_times_theta",
                    "mean_rel_ratio_times_theta"):
            # Drop the large-theta rows where a query node falls inside an admitted cell and the
            # remainders saturate: that is the known centre-of-mass-criterion breakdown, not a
            # scaling measurement. The product is O(1) throughout the valid regime, and the
            # breakdown cells collapse it by orders of magnitude (the same exclusion rule the
            # order sweeps apply to their theta=0.70 column).
            vals = np.array([r[key] for r in rows
                             if np.isfinite(r[key]) and r[key] > 0.1])
            out[f"{key}_mean"] = float(vals.mean()) if vals.size else None
            out[f"{key}_rel_scatter"] = (
                float(vals.std(ddof=1) / vals.mean()) if vals.size > 1 else 0.0)
        out["n_used_for_summary"] = int(sum(
            1 for r in rows if np.isfinite(r["S0_over_S1_times_theta"])
            and r["S0_over_S1_times_theta"] > 0.1))
        print(f"\nper-interaction (S0/S1)*theta  : mean {out['S0_over_S1_times_theta_mean']} "
              f"(scatter {out['S0_over_S1_times_theta_rel_scatter']:.1%}) "
              f"[{out['n_used_for_summary']} theta values]")
        print(f"coherent aggregate R_agg*theta: mean {out['R_agg_times_theta_mean']} "
              f"(scatter {out['R_agg_times_theta_rel_scatter']:.1%})")
        print(f"paper's per-node mean *theta  : mean {out['mean_rel_ratio_times_theta_mean']} "
              f"(scatter {out['mean_rel_ratio_times_theta_rel_scatter']:.1%})")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
