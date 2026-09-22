#!/usr/bin/env python
"""Particle-mesh (PM) baseline: the cheap gravity solver cosmology actually uses.

The paper's "is there a cheaper way to obtain this field?" section compares against a k-NN cutoff,
which no cosmologist would use for gravity. The standard cheap solver is **particle-mesh**: deposit
masses on a grid, solve the Poisson equation with FFTs, difference the potential for the force, and
interpolate back. That is what every production cosmology code uses for the long-range force, and a
referee is entitled to ask why it is absent from the comparison.

WHAT THIS MEASURES, and on what footing

Same snapshot, same N, same Q, same softening as the k-NN baseline (Appendix K), so PM slots in
beside it: CAMELS L25n256, N=100,000, Q=2,048, theta=0.5, max_leaf=8. For each mesh M we report

  * force and tidal relative error at the query nodes, against the same brute-force reference;
  * the wall clock for the FULL field (deposit + FFT + gradient + interpolate to all N), which is what
    has to be compared with the tree's full forward pass;
  * the cost breakdown, because the mesh's cost is set by M and not by N.

THREE THINGS THAT DECIDE WHETHER THIS COMPARISON IS FAIR, all handled explicitly

  1. **Boundary conditions.** The box is periodic; FFT-Poisson on a periodic grid is the canonical
     solver and we use it. The tree treats the box as isolated. Dropping the k=0 mode makes PM return
     the *peculiar* force, so the two differ by a uniform vector plus genuine image contributions. A
     uniform offset has zero gradient, so the **tidal comparison is unaffected**; for the force we
     report both the raw error and the error after removing each field's own mass-weighted mean, and
     say which is which.
  2. **PM is a long-range solver.** In production it is always paired with a short-range direct sum
     (tree-PM). Bare PM's error is therefore concentrated below the mesh scale, which is exactly where
     the tidal tensor lives, so this comparison is generous to PM on cost and harsh on it in accuracy.
     Both directions are stated rather than picked.
  3. **Interpolation error is part of PM.** CIC deposition and CIC read-out each smear by a cell; that
     error is intrinsic to the method, not an implementation artefact, so it stays in the number.

Usage:
    python scripts/eval_pm_baseline.py --npz data_cache/camels_2M3.npz --n 100000 \
        --mesh 64 128 256 --out outputs/pm_baseline.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_ROOT, "src"))

from exact_nbody_sampled import exact_field, tree_field          # noqa: E402
from laniakea_hmmp.models.barnes_hut import BarnesHutTree        # noqa: E402


# ------------------------------------------------------------------------------------------------
# PM machinery. Everything periodic, everything float64: the point is to measure the METHOD, and
# float32 FFT noise would sit on top of the quantity being measured.
# ------------------------------------------------------------------------------------------------
def cic_deposit(pos: np.ndarray, mass: np.ndarray, m: int, box: float) -> np.ndarray:
    """Cloud-in-cell mass assignment onto an m^3 grid. Trilinear: 8 cells per particle."""
    dx = box / m
    g = np.zeros((m, m, m), dtype=np.float64)
    u = pos / dx - 0.5                      # cell-centred coordinates
    i0 = np.floor(u).astype(np.int64)
    f = u - i0
    for di in (0, 1):
        wi = (1.0 - f[:, 0]) if di == 0 else f[:, 0]
        for dj in (0, 1):
            wj = (1.0 - f[:, 1]) if dj == 0 else f[:, 1]
            for dk in (0, 1):
                wk = (1.0 - f[:, 2]) if dk == 0 else f[:, 2]
                ii, jj, kk = (i0[:, 0] + di) % m, (i0[:, 1] + dj) % m, (i0[:, 2] + dk) % m
                np.add.at(g, (ii, jj, kk), mass * wi * wj * wk)
    return g


def cic_read(field: np.ndarray, pos: np.ndarray, box: float) -> np.ndarray:
    """Trilinear read-out of a grid field at particle positions.

    `field` may be scalar ``(m,m,m)`` or carry trailing components, e.g. ``(m,m,m,3)`` for a vector or
    ``(m,m,m,3,3)`` for a tensor. The weights broadcast over those trailing axes.
    """
    m = field.shape[0]
    dx = box / m
    u = pos / dx - 0.5
    i0 = np.floor(u).astype(np.int64)
    f = u - i0
    out = np.zeros((pos.shape[0],) + field.shape[3:], dtype=np.float64)
    for di in (0, 1):
        wi = (1.0 - f[:, 0]) if di == 0 else f[:, 0]
        for dj in (0, 1):
            wj = (1.0 - f[:, 1]) if dj == 0 else f[:, 1]
            for dk in (0, 1):
                wk = (1.0 - f[:, 2]) if dk == 0 else f[:, 2]
                ii, jj, kk = (i0[:, 0] + di) % m, (i0[:, 1] + dj) % m, (i0[:, 2] + dk) % m
                w = (wi * wj * wk).reshape((pos.shape[0],) + (1,) * len(field.shape[3:]))
                out += field[ii, jj, kk] * w
    return out


def pm_solve(pos: np.ndarray, mass: np.ndarray, m: int, box: float, softening: float):
    """One PM solve. Returns (force_on_grid[...,3], tidal_on_grid[...,3,3], timing dict).

    The Green's function is the one consistent with a 7-point finite-difference Laplacian and a
    2-point central-difference gradient -- the standard pairing. Using a spectral gradient instead
    would pair with a spectral Laplacian and behave differently at the Nyquist scale, which is
    precisely the scale PM is worst at; the standard pairing is the honest choice.
    """
    t = {}
    t0 = time.perf_counter()
    rho = cic_deposit(pos, mass, m, box)
    t["deposit_s"] = time.perf_counter() - t0

    dx = box / m
    k1 = 2.0 * np.pi * np.fft.fftfreq(m, d=dx)
    kx, ky, kz = np.meshgrid(k1, k1, k1, indexing="ij")
    # symbol of the 7-point Laplacian; this is what the FFT inverts
    k2 = ((2.0 - 2.0 * np.cos(kx * dx)) + (2.0 - 2.0 * np.cos(ky * dx))
          + (2.0 - 2.0 * np.cos(kz * dx))) / dx ** 2
    k2[0, 0, 0] = np.inf                      # the k=0 mode is dropped: PM returns the peculiar field

    t0 = time.perf_counter()
    rho_k = np.fft.fftn(rho)
    # The grid holds MASS per cell, so the density is rho/dx^3. Getting this wrong is a pure scale
    # error that a relative-error metric reports as "100% wrong" with no hint of the cause, so the
    # caller prints the amplitude ratio in addition to the error.
    phi_k = -4.0 * np.pi * (rho_k / dx ** 3) / k2      # G = 1, matching the code's force convention
    phi = np.fft.ifftn(phi_k).real
    t["fft_s"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    grad = np.empty((m, m, m, 3), dtype=np.float64)
    for ax in range(3):
        # central difference, periodic; the force is -grad(phi)
        grad[..., ax] = -(np.roll(phi, -1, axis=ax) - np.roll(phi, 1, axis=ax)) / (2.0 * dx)

    # The tidal tensor is the Jacobian of the force, so it is the central difference of the force
    # grid, taken with the SAME operator that produced the force. `T[..., i, j] = d a_i / d x_j`,
    # matching the paper's convention, which is why the sign is not flipped here.
    tidal = np.empty((m, m, m, 3, 3), dtype=np.float64)
    for j in range(3):
        for i in range(3):
            tidal[..., i, j] = (np.roll(grad[..., i], -1, axis=j)
                                - np.roll(grad[..., i], 1, axis=j)) / (2.0 * dx)
    t["gradient_s"] = time.perf_counter() - t0
    return grad, tidal, t


def binned_rel_err(approx: torch.Tensor, exact: torch.Tensor, rho_q: np.ndarray,
                   n_bins: int = 4) -> list[dict]:
    """Per-node relative error split by local density, over quantiles of the query nodes.

    A single number hides WHERE a method fails. The tree's error and a mesh's error are not
    concentrated in the same places -- a mesh smooths below its cell, so it should fail hardest in
    the dense regions where the small-scale structure is -- and that difference is more informative
    than the aggregate.
    """
    den = exact.norm(dim=-1).clamp_min(1e-30)
    e = ((approx - exact).norm(dim=-1) / den).numpy()
    edges = np.quantile(rho_q, np.linspace(0, 1, n_bins + 1))
    edges[-1] += 1e-30
    out = []
    for b in range(n_bins):
        sel = (rho_q >= edges[b]) & (rho_q < edges[b + 1])
        if sel.sum() < 5:
            continue
        out.append({"bin": b, "rho_lo": float(edges[b]), "rho_hi": float(edges[b + 1]),
                    "n": int(sel.sum()), "err_mean": float(e[sel].mean()),
                    "err_median": float(np.median(e[sel]))})
    return out


def rel_err_row(approx: torch.Tensor, exact: torch.Tensor) -> dict:
    """Per-node relative error, mean and median, as everywhere else in this paper."""
    den = exact.norm(dim=-1).clamp_min(1e-30)
    e = (approx - exact).norm(dim=-1) / den
    return {"mean": float(e.mean()), "median": float(torch.median(e)),
            "max": float(e.max())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--n", type=int, default=100000)
    ap.add_argument("--n-query", type=int, default=2048)
    ap.add_argument("--mesh", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--theta", type=float, default=0.5)
    ap.add_argument("--max-leaf", type=int, default=8)
    ap.add_argument("--max-depth", type=int, default=20)
    ap.add_argument("--size-pad", type=float, default=1.05)
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--opening-mode", default="com", choices=["com", "center", "surface"])
    ap.add_argument("--no-tree", action="store_true",
                    help="skip the in-process tree evaluation (expensive at large N on CPU; the "
                         "tree's numbers at those N are already in the paper)")
    ap.add_argument("--out", default="outputs/pm_baseline.json")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    data = np.load(args.npz, allow_pickle=True)
    n_tot = data["pos"].shape[0]
    n = min(args.n, n_tot)
    sel = np.sort(rng.choice(n_tot, size=n, replace=False)) if n_tot > n else np.arange(n_tot)
    pos = data["pos"][sel].astype(np.float64)
    mass = data["mass"][sel].astype(np.float64)
    box = float(data["box_len"]) if "box_len" in data.files else float(pos.max() + 1e-6)
    qsel = np.sort(rng.choice(n, size=min(args.n_query, n), replace=False))
    # local density at the query nodes, for the binned breakdown. The npz carries `true_density`
    # for every particle; if it is absent the breakdown is skipped rather than invented.
    rho_all = data["true_density"][sel] if "true_density" in data.files else None
    print(f"[pm] n={n} Q={qsel.size} box={box:g} theta={args.theta} meshes={args.mesh}")

    pos_t = torch.from_numpy(pos.astype(np.float32))
    mass_t = torch.from_numpy(mass.astype(np.float32))

    # ---- reference: the same brute-force sum everything else in this paper is measured against ----
    q_t = torch.from_numpy(qsel)
    t0 = time.perf_counter()
    fe, te = exact_field(pos_t, mass_t, q_t, args.softening, 32)
    t_exact = time.perf_counter() - t0
    print(f"[pm] exact reference at Q={qsel.size}: {t_exact:.2f}s")

    # ---- the tree, in the same process so the comparison is not across machines ------------------
    q = qsel
    tf = tt = None
    t_tree = None
    if not args.no_tree:
        t0 = time.perf_counter()
        center = pos_t.mean(0).detach()
        size = float((pos_t.max(0).values - pos_t.min(0).values).max().item()) * args.size_pad
        tree = BarnesHutTree(pos_t, center=center, size=size, max_leaf=args.max_leaf,
                             max_depth=args.max_depth)
        moments = tree.moments(mass_t)
        tf, tt, _, _ = tree_field(tree, moments, pos_t, mass_t, q_t, args.theta, False,
                                  opening_mode=args.opening_mode, softening=args.softening)
        t_tree = time.perf_counter() - t0
        print(f"[pm] tree (build + field at Q): {t_tree:.2f}s", flush=True)
    result = {
        "config": {"npz": os.path.basename(args.npz), "n": n, "n_query": int(qsel.size),
                   "box": box, "theta": args.theta, "max_leaf": args.max_leaf,
                   "size_pad": args.size_pad, "softening": args.softening, "seed": args.seed,
                   "opening_mode": args.opening_mode, "meshes": args.mesh},
        "exact_reference_s": t_exact,
        "tree": ({"force": rel_err_row(tf, fe), "tidal": rel_err_row(tt.flatten(1), te.flatten(1)),
                  "build_and_field_s": t_tree}
                 if tf is not None else None),
        "pm": {},
        "note": ("PM is periodic (k=0 dropped, so it returns the peculiar force) and the tree is "
                 "isolated. A uniform offset has no gradient, so `tidal` is unaffected; `force` is "
                 "reported raw and `force_mean_sub` after removing each field's own mass-weighted "
                 "mean over the query set. PM is a long-range solver: in production it is paired with "
                 "a short-range direct sum (tree-PM), and bare PM's error below the mesh scale is "
                 "what that partner exists to fix. CIC deposit and read-out error is included, "
                 "because it is intrinsic to the method."),
    }
    if result["tree"] is not None:
        print(f"[pm] tree   force mean {result['tree']['force']['mean']:.4e}  "
              f"tidal mean {result['tree']['tidal']['mean']:.4e}")

    # The uniform-box field: the field of the box's own mean density, filling the box. Periodic
    # FFT-Poisson cannot return it (k=0 is dropped), while the isolated tree and the brute-force sum
    # both carry it. It has to be computed rather than assumed -- (4 pi G rho/3) r is the SPHERE
    # formula and this box is a cube, where it is wrong by 8%. Summed over a converged grid.
    m_u = 128
    dx_u = box / m_u
    uidx = np.stack(np.meshgrid(*[np.arange(m_u)] * 3, indexing="ij"), -1).reshape(-1, 3)
    ucells = (uidx + 0.5) * dx_u
    ucm = np.full(ucells.shape[0], (mass.sum() / box ** 3) * dx_u ** 3)
    qpos = pos[q]
    a_uni = np.zeros((qpos.shape[0], 3))
    for j in range(a_uni.shape[0]):
        d = ucells - qpos[j]
        r2 = np.maximum((d * d).sum(-1), 1e-30)
        a_uni[j] = (ucm[:, None] * d * (r2 ** -1.5)[:, None]).sum(0)
    result["uniform_box_field_mean"] = float(np.linalg.norm(a_uni, axis=-1).mean())
    result["exact_force_mean_isolated"] = float(fe.double().norm(dim=-1).mean())
    result["background_over_peculiar"] = float(
        np.linalg.norm(a_uni, axis=-1).mean()
        / np.linalg.norm(fe.double().numpy() - a_uni, axis=-1).mean())
    print(f"[pm] uniform-box (k=0) term: mean {result['uniform_box_field_mean']:.3f} against an "
          f"isolated force of {result['exact_force_mean_isolated']:.3f} "
          f"({result['background_over_peculiar']:.2f}x the peculiar part)", flush=True)

    if tf is not None and rho_all is not None:
        result["tree"]["force_err_by_density"] = binned_rel_err(tf, fe, rho_all[q])
        result["tree"]["tidal_err_by_density"] = binned_rel_err(tt.flatten(1), te.flatten(1),
                                                                rho_all[q])

    mass_q = mass_t[q_t].double()
    w = mass_q / mass_q.sum()
    fe_mean = (fe.double() * w[:, None]).sum(0)
    te_flat = te.flatten(1)

    for m in args.mesh:
        fg, tg, tm = pm_solve(pos, mass, m, box, args.softening)

        t0 = time.perf_counter()
        f_q = torch.from_numpy(cic_read(fg, pos[q], box))
        t_q = torch.from_numpy(cic_read(tg, pos[q], box))
        tm["read_at_queries_s"] = time.perf_counter() - t0

        t0 = time.perf_counter()
        cic_read(fg, pos, box)                      # the full field, all N nodes
        tm["read_all_nodes_s"] = time.perf_counter() - t0
        tm["full_field_s"] = (tm["deposit_s"] + tm["fft_s"] + tm["gradient_s"]
                              + tm["read_all_nodes_s"])

        fpm_mean = (f_q.double() * w[:, None]).sum(0)
        entry = {
            "force_periodic": rel_err_row(f_q, fe),
            "force_isolated": rel_err_row(f_q.double() + torch.from_numpy(a_uni), fe.double()),
            "force_mean_sub": rel_err_row(f_q.double() - fpm_mean, fe.double() - fe_mean),
            "tidal": rel_err_row(t_q.flatten(1), te_flat),
            "tidal_trace_removed": rel_err_row(
                (t_q - (t_q.diagonal(dim1=-2, dim2=-1).sum(-1) / 3.0)[:, None, None]
                 * torch.eye(3, dtype=t_q.dtype)).flatten(1), te_flat),
            "tidal_cosine": float(torch.nn.functional.cosine_similarity(
                t_q.flatten(1).double(), te_flat.double(), dim=-1).mean()),
            "force_cosine": float(torch.nn.functional.cosine_similarity(
                f_q.double(), fe.double(), dim=-1).mean()),
            "trace_ratio": float((t_q[..., 0, 0] + t_q[..., 1, 1] + t_q[..., 2, 2]).abs().mean()
                                 / te_flat.norm(dim=-1).mean()),
            "mean_offset": float(fpm_mean.norm() / fe.double().norm(dim=-1).mean()),
            "amplitude_ratio": float(f_q.double().norm(dim=-1).mean()
                                     / fe.double().norm(dim=-1).mean()),
            "particles_per_cell": n / m ** 3,
            "force_err_by_density": (binned_rel_err(f_q, fe, rho_all[q])
                                     if rho_all is not None else None),
            "tidal_err_by_density": (binned_rel_err(t_q.flatten(1), te_flat, rho_all[q])
                                     if rho_all is not None else None),
            "timing": tm,
            "cell_size": box / m,
            "cells": m ** 3,
        }
        result["pm"][str(m)] = entry
        print(f"[pm] M={m:>4} ({m**3:>9} cells, dx={box/m:.3f}, {n/m**3:.3f} part/cell)  "
              f"force: periodic {entry['force_periodic']['mean']:.3e} -> isolated "
              f"{entry['force_isolated']['mean']:.3e}  |  tidal {entry['tidal']['mean']:.3e} "
              f"(trace-removed {entry['tidal_trace_removed']['mean']:.3e})  "
              f"|a|ratio {entry['amplitude_ratio']:.3f}  full-field {tm['full_field_s']:.2f}s",
              flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(f"[pm] wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
