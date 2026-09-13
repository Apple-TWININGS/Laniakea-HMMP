#!/usr/bin/env python
"""Does the second-derivative error matter *physically*? Eigenvalues, axes, and class flips.

A Frobenius-norm error on the tidal tensor is not the quantity a cosmologist uses. What the tidal
field is for is the local classification of the environment (Zel'dovich: the signs of the three
eigenvalues separate voids, sheets, filaments and clusters) and the orientation of the principal
axis. An operator can have a small norm error and still flip classifications, or a larger norm
error that is mostly a uniform scale. This script measures the errors that matter:

  * per-eigenvalue error, relative to the node's own spectral scale
  * principal-axis misalignment, in degrees (eigenvector signs are arbitrary, so take the acute
    angle)
  * the fraction of query nodes whose Zel'dovich class (the number of positive eigenvalues)
    differs from the exact one

against the exact tidal tensor, for p=0 (monopole far field) and p=1 (with the quadrupole), on the
same tree and the same interaction list, at several opening angles.

    python scripts/eval_tidal_eigenmetrics.py --npz camels_2M3.npz --n 100000 --n-query 4096
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from exact_nbody_sampled import exact_field, tree_field  # noqa: E402

from laniakea_hmmp.models.barnes_hut import BarnesHutTree  # noqa: E402


def eigen_metrics(approx: torch.Tensor, exact: torch.Tensor, min_separation: float = 1.5) -> dict:
    """Eigenvalue / eigenvector / classification errors for symmetric 3x3 tensors.

    Eigenvectors of a symmetric tensor are only well conditioned when the corresponding
    eigenvalues are separated, and a principal axis is meaningless at a node whose two largest
    |eigenvalues| are nearly equal. Misalignment is therefore reported twice: over all nodes, and
    restricted to nodes whose top two |eigenvalues| differ by at least ``min_separation``. Quote
    the restricted number; the unrestricted one is kept so the effect of degeneracy stays visible.
    """
    lam_a, vec_a = torch.linalg.eigh(approx)          # ascending eigenvalues
    lam_e, vec_e = torch.linalg.eigh(exact)

    # Spectral scale of each node, used to normalise the eigenvalue error without dividing by an
    # eigenvalue that may legitimately be near zero.
    scale = lam_e.abs().max(dim=-1).values.clamp_min(1e-30)
    dlam = (lam_a - lam_e).abs()
    dlam_rel = dlam / scale.unsqueeze(-1)

    # Principal axis = the eigenvector of the largest-|eigenvalue| direction (eigh sorts
    # ascending, but the largest magnitude may be either end, so pick explicitly).
    abs_e = lam_e.abs()
    k_a = lam_a.abs().argmax(dim=-1)
    k_e = abs_e.argmax(dim=-1)
    v_a = vec_a.gather(2, k_a.view(-1, 1, 1).expand(-1, 3, 1)).squeeze(-1)
    v_e = vec_e.gather(2, k_e.view(-1, 1, 1).expand(-1, 3, 1)).squeeze(-1)
    cos = (v_a * v_e).sum(-1).abs().clamp(max=1.0)
    angle_deg = torch.rad2deg(torch.arccos(cos))

    # Separation of the top two |eigenvalues| at the EXACT tensor.
    top2 = abs_e.topk(2, dim=-1).values
    separation = top2[:, 0] / top2[:, 1].clamp_min(1e-30)
    ok = separation >= min_separation
    n_ok = int(ok.sum().item())

    # Mean misalignment over all three axes (matched by index, signs ignored).
    cos_all = (vec_a * vec_e).sum(1).abs().clamp(max=1.0)
    mean_angle_all = torch.rad2deg(torch.arccos(cos_all)).mean(dim=-1)

    pos_a = (lam_a > 0).sum(dim=-1)
    pos_e = (lam_e > 0).sum(dim=-1)

    ang_ok = angle_deg[ok] if n_ok else angle_deg
    return {
        "n_nodes": int(approx.shape[0]),
        "eig_rel_err_mean": float(dlam_rel.mean().item()),
        "eig_rel_err_max": float(dlam_rel.max().item()),
        "eig_rel_err_by_index": [float(dlam_rel[:, i].mean().item()) for i in range(3)],
        "principal_axis_angle_deg_mean": float(angle_deg.mean().item()),
        "principal_axis_angle_deg_median": float(angle_deg.median().item()),
        "principal_axis_angle_deg_p95": float(torch.quantile(angle_deg, 0.95).item()),
        "principal_axis_angle_deg_max": float(angle_deg.max().item()),
        "mean_axis_angle_deg": float(mean_angle_all.mean().item()),
        "n_separated": n_ok,
        "separated_fraction": float(n_ok / max(approx.shape[0], 1)),
        "principal_axis_angle_deg_mean_sep": float(ang_ok.mean().item()),
        "principal_axis_angle_deg_p95_sep": float(torch.quantile(ang_ok, 0.95).item()),
        "principal_axis_angle_deg_max_sep": float(ang_ok.max().item()),
        "zel_dovich_class_flip_fraction": float((pos_a != pos_e).float().mean().item()),
        "zel_dovich_exact_class_fraction": [
            float((pos_e == k).float().mean().item()) for k in range(4)
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", default=None)
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--grid-n", type=int, default=32)
    ap.add_argument("--n-query", type=int, default=4096)
    ap.add_argument("--theta-list", type=float, nargs="+", default=[0.3, 0.5, 0.7])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-leaf", type=int, default=16)
    ap.add_argument("--max-depth", type=int, default=20)
    ap.add_argument("--softening", type=float, default=1e-4)
    # FIXED: this list omitted "com" while scripts/exact_nbody_sampled.py:tree_field accepts
    # ["center", "surface", "com"] and defaults to "com". The omission is why Table tab:eigen ended
    # up carrying centre-of-mass *labels* on numbers this script could only produce with the
    # distance-to-cell test: `--opening-mode com` was rejected outright, and the default was
    # "center", so a run invoked without the flag silently measured the wrong criterion.
    ap.add_argument("--opening-mode", default="com", choices=["center", "surface", "com"])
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
        pos_np, mass_np = data["pos"][sel].astype(np.float32), data["mass"][sel].astype(np.float32)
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

    qsel = torch.from_numpy(np.sort(rng.choice(n, size=min(args.n_query, n), replace=False))).to(dev)
    chunk = max(1, min(256, int(4.0e7 // max(n, 1))))
    _fe, te = exact_field(pos, mass, qsel, args.softening, chunk)

    lam_e = torch.linalg.eigh(te)[0]
    print(f"[{label}] n={n} Q={int(qsel.numel())} opening={args.opening_mode} "
          f"max_leaf={args.max_leaf}")
    print("exact eigenvalue scale per node: median |lambda|max = "
          f"{float(lam_e.abs().max(dim=-1).values.median().item()):.4e}")
    print(f"{'theta':>6} {'p':>2} | {'eig rel err':>12} {'p95 axis deg':>13} "
          f"{'p95 axis sep':>13} {'mean axis sep':>14} {'class flip':>11} {'sep frac':>9}")

    out = {"dataset": label, "n": n, "n_query": int(qsel.numel()), "seed": args.seed,
           "max_leaf": args.max_leaf, "opening_mode": args.opening_mode, "rows": []}
    for theta in args.theta_list:
        for order in (0, 1):
            _fa, ta, n_far, n_near = tree_field(tree, moments, pos, mass, qsel, theta,
                                                bool(order), opening_mode=args.opening_mode)
            m = eigen_metrics(ta, te)
            m.update({"theta": theta, "p": order, "n_far_entries": int(n_far),
                      "n_near_entries": int(n_near)})
            out["rows"].append(m)
            print(f"{theta:>6.2f} {order:>2} | {m['eig_rel_err_mean']:>12.4e} "
                  f"{m['principal_axis_angle_deg_p95']:>13.3f} "
                  f"{m['principal_axis_angle_deg_p95_sep']:>13.3f} "
                  f"{m['principal_axis_angle_deg_mean_sep']:>14.3f} "
                  f"{m['zel_dovich_class_flip_fraction']:>11.4f} "
                  f"{m['separated_fraction']:>9.3f}")

    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=2)
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
