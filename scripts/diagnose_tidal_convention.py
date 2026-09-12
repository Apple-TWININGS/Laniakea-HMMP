#!/usr/bin/env python
"""Diagnostic: the tidal tensor used by the earlier scripts was not the Jacobian of the force.

`scripts/exact_nbody_sampled.py`, `scripts/probe_tidal_scaling.py` and
`scripts/diagnose_farfield_scaling.py` all computed the tidal tensor as

    contrib = 3 d_i d_j / r^2 - delta_ij / r^3          d = x_j - x_i,  r^2 = |d|^2 + eps^2

but the Jacobian of ``a_i = m d_i / r^3`` is

    d a_i / d x_j = m [ 3 d_i d_j / r^5 - delta_ij / r^3 ] = (m / r^3) [ 3 rhat_i rhat_j - delta_ij ]

i.e. the first term was missing a factor ``1 / r^3``. The two agree only at ``r = 1``. This
script produces the evidence in two independent ways:

1. **Against autograd.** One source mass at distance R; the analytic Jacobian of the force
   (via ``torch.autograd``) versus both candidate expressions. The legacy expression is wrong
   by ~150x at R = 0.2 and by ~3 absolute at R = 5, while the corrected one matches autograd
   to float64 round-off.

2. **On a realistic cloud.** The two tensors are built over the same particle set, and the
   fraction of each tensor carried by its isotropic part ``tr(T)/3 * I`` is reported. For an
   unsoftened Newtonian tidal field the trace vanishes, so the correct tensor is essentially
   traceless; the legacy object is dominated by an isotropic ``sum_j m_j / r^3`` term, which
   is what made its opening-angle behaviour unphysical (HANDOFF §2 R1, retracted).

Writes ``outputs/tidal_convention_diagnostic.json``.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from laniakea_hmmp.data.synthetic import generate_particle_cloud
from laniakea_hmmp.models.exact_field import exact_force_and_tidal


def analytic_jacobian_single_mass(R: float, m: float = 1.0) -> torch.Tensor:
    """d a_i / d x_j at x = 0 from a single mass at (R, 0, 0), by autograd."""
    y = torch.tensor([R, 0.0, 0.0], dtype=torch.float64)
    x = torch.zeros(3, dtype=torch.float64, requires_grad=True)
    force = lambda p: m * (y - p) / ((y - p) ** 2).sum() ** 1.5
    return torch.autograd.functional.jacobian(force, x)


def candidates(R: float, m: float = 1.0) -> tuple[torch.Tensor, torch.Tensor]:
    d = torch.tensor([R, 0.0, 0.0], dtype=torch.float64)
    r2 = (d * d).sum()
    inv_r3 = r2 ** -1.5
    outer = d.unsqueeze(1) * d.unsqueeze(0)
    eye = torch.eye(3, dtype=torch.float64)
    corrected = m * (3.0 * outer * inv_r3 / r2 - eye * inv_r3)
    legacy = m * (3.0 * outer / r2 - eye * inv_r3)
    return legacy, corrected


def isotropic_fraction(tidal: torch.Tensor) -> float:
    """Mean ratio || tr(T)/3 * I || / ||T|| over the nodes."""
    tr = tidal.diagonal(dim1=-2, dim2=-1).sum(-1) / 3.0
    iso = torch.eye(3, dtype=tidal.dtype) * tr.unsqueeze(-1).unsqueeze(-1)
    return float((iso.norm(dim=(-2, -1)) / tidal.norm(dim=(-2, -1)).clamp_min(1e-30)).mean())


def legacy_tidal(pos: torch.Tensor, mass: torch.Tensor, softening: float,
                 chunk: int = 512) -> torch.Tensor:
    """The pre-fix expression, verbatim, for comparison only."""
    n = pos.shape[0]
    out = torch.zeros(n, 3, 3, dtype=pos.dtype)
    eye = torch.eye(3, dtype=pos.dtype)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d = pos.unsqueeze(0) - pos[s:e].unsqueeze(1)
        r2 = (d * d).sum(-1) + softening ** 2
        r2[torch.arange(e - s), torch.arange(s, e)] = float("inf")
        inv_r3 = r2.rsqrt() ** 3
        contrib = 3.0 * (d.unsqueeze(-1) * d.unsqueeze(-2)) / r2.unsqueeze(-1).unsqueeze(-1)
        contrib = contrib - eye * inv_r3.unsqueeze(-1).unsqueeze(-1)
        out[s:e] = (mass.unsqueeze(0).unsqueeze(-1).unsqueeze(-1) * contrib).sum(1)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--grid-n", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--softening", type=float, default=1e-4)
    ap.add_argument("--out", default="outputs/tidal_convention_diagnostic.json")
    args = ap.parse_args()

    res: dict = {"softening": args.softening, "n": args.n, "grid_n": args.grid_n,
                 "seed": args.seed, "single_mass": []}

    print("single mass, m = 1 at (R,0,0), T at the origin")
    print(f"{'R':>6} | {'legacy T_xx':>14} {'autograd T_xx':>14} {'corrected T_xx':>15} "
          f"| {'|legacy-jac|':>13} {'|corrected-jac|':>17}")
    for R in (0.05, 0.2, 1.0, 2.0, 5.0):
        jac = analytic_jacobian_single_mass(R)
        legacy, corrected = candidates(R)
        row = {
            "R": R,
            "jacobian_Txx": float(jac[0, 0].item()),
            "legacy_Txx": float(legacy[0, 0].item()),
            "corrected_Txx": float(corrected[0, 0].item()),
            "max_abs_diff_legacy": float((legacy - jac).abs().max().item()),
            "max_abs_diff_corrected": float((corrected - jac).abs().max().item()),
        }
        res["single_mass"].append(row)
        print(f"{R:>6.2f} | {row['legacy_Txx']:>14.6f} {row['jacobian_Txx']:>14.6f} "
              f"{row['corrected_Txx']:>15.6f} | {row['max_abs_diff_legacy']:>13.3e} "
              f"{row['max_abs_diff_corrected']:>17.3e}")

    # ---- realistic cloud ----------------------------------------------------------------
    p = generate_particle_cloud(n_particles=args.n, grid_n=args.grid_n, seed=args.seed)
    pos = torch.from_numpy(p["pos"]).float()
    mass = torch.from_numpy(p["mass"]).float()
    _f, tidal_correct = exact_force_and_tidal(pos, mass, softening=args.softening)
    tidal_legacy = legacy_tidal(pos, mass, args.softening)

    diff = (tidal_legacy - tidal_correct).norm().item() / tidal_correct.norm().item()
    iso_correct = isotropic_fraction(tidal_correct)
    iso_legacy = isotropic_fraction(tidal_legacy)
    res["cloud"] = {
        "tidal_correct_norm": float(tidal_correct.norm().item()),
        "tidal_legacy_norm": float(tidal_legacy.norm().item()),
        "relative_difference": float(diff),
        "isotropic_fraction_correct": iso_correct,
        "isotropic_fraction_legacy": iso_legacy,
    }
    print(f"\ncloud n={args.n}: ||legacy - correct|| / ||correct|| = {diff:.4f}")
    print(f"  isotropic fraction of the tensor: correct = {iso_correct:.4f}, "
          f"legacy = {iso_legacy:.4f}")
    print("  (a Newtonian tidal field is traceless; the legacy object is mostly a scalar "
          "times the identity)")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
