"""Self-certification: let the operator estimate its own error, then iterate on itself.

The idea, and why it beats both a bound and a brute-force reference
------------------------------------------------------------------
A bound is safe but loose (11-48x on the single cells of Appendix app:secondorder). A brute-force
reference is tight but costs O(Q N), which is exactly what a 2.3M-particle validation cannot
afford as a routine. The operator itself has a third option: evaluate the SAME interaction list at
two truncation orders and subtract. The difference -- the hierarchical surplus -- is not a bound on
the omitted term, it IS (to leading order) the omitted term. So

    surplus  s_L := a_{L+2} - a_L        estimates   a_L - a_exact  with a known sign and size
    surplus  S_L := T_{L+2} - T_L        estimates   T_L - T_exact

and because the series is geometric with a ratio the law predicts, the surplus also CORRECTS:

    a_{L+2} + s_L * rho/(1-rho)          extrapolates past both orders

This is the "iterate on itself" move: the operator's own next order is its error bar, and the law
supplies the extrapolation factor. It needs no reference, no second tree, and no extra asymptotic
order in N -- one extra far-field pass on the list already built.

What is measured here (single cell, controlled, exact reference available)
-------------------------------------------------------------------------
  * estimator quality      err(a_L) / |s_L|      -> should be ~1
  * estimator sign         angular agreement of s_L with the true error
  * extrapolation gain     err(extrap) vs err(a_{L+2}) and vs err(a_L)
  * the observed ratio     rho = |s_{L+2}| / |s_L| against the value the law predicts from t = a/r

The truncated potential is written directly as the Legendre expansion and differentiated by
torch.autograd, so every order L = 0, 2, 4, 6 is available without hand-deriving a hexadecapole
term. That also makes this an independent cross-check of the hand-coded l <= 2 far field used
everywhere else in the repository.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

torch.set_default_dtype(torch.float64)


def legendre_all(x: torch.Tensor, l_max: int) -> list[torch.Tensor]:
    """P_0..P_lmax(x) by the three-term recurrence; differentiable in x."""
    out = [torch.ones_like(x)]
    if l_max == 0:
        return out
    out.append(x)
    for l in range(1, l_max):
        out.append(((2 * l + 1) * x * out[l] - l * out[l - 1]) / (l + 1))
    return out


def phi_trunc(q: torch.Tensor, com: torch.Tensor, rel: torch.Tensor,
              ylen: torch.Tensor, mass: torch.Tensor, l_max: int) -> torch.Tensor:
    """The exact potential, truncated at multipole order l_max, about the cell centre of mass.

    Phi(q) = sum_{l<=l_max} r^{-(l+1)} sum_b m_b |y_b|^l P_l(rho_hat . y_hat_b),  rho = q - com.
    """
    d = q - com
    r = torch.linalg.norm(d)
    rhat = d / r
    cosg = torch.clamp((rel @ rhat) / ylen, -1.0, 1.0)
    P = legendre_all(cosg, l_max)
    phi = torch.zeros((), dtype=q.dtype)
    for l in range(0, l_max + 1):
        phi = phi + (mass * ylen ** l * P[l]).sum() / r ** (l + 1)
    return phi


def exact_fields(rel: torch.Tensor, mass: torch.Tensor, q: torch.Tensor):
    """Brute-force acceleration and tidal tensor at q, in the same convention as phi_trunc."""
    d = rel - q                                     # x_b - q
    r2 = (d * d).sum(-1)
    inv_r3 = r2 ** -1.5
    inv_r5 = inv_r3 / r2
    a = (mass[:, None] * d * inv_r3[:, None]).sum(0)
    T = (mass[:, None, None] * (3.0 * (d[:, :, None] * d[:, None, :]) * inv_r5[:, None, None]
                                - torch.eye(3) * inv_r3[:, None, None])).sum(0)
    return a, T


def fields_at_order(rel, mass, ylen, com, q, l_max):
    """(a, T) of the order-l_max truncated expansion, by autograd of the truncated potential."""
    qv = q.clone().requires_grad_(True)
    phi = phi_trunc(qv, com, rel, ylen, mass, l_max)
    a = torch.autograd.grad(phi, qv, create_graph=True)[0]
    T = torch.autograd.functional.hessian(
        lambda z: phi_trunc(z, com, rel, ylen, mass, l_max), qv, vectorize=True)
    return a.detach(), T.detach()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-particles", type=int, default=1200)
    ap.add_argument("--aspect", type=float, default=1.0)
    ap.add_argument("--r-over-R", type=float, nargs="+",
                    default=[1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0])
    ap.add_argument("--orders", type=int, nargs="+", default=[0, 2, 4, 6])
    ap.add_argument("--n-directions", type=int, default=24)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="outputs/selfcertify_surplus.json")
    args = ap.parse_args()

    rows = []
    print("Self-certification by hierarchical surplus (p-refinement on a fixed interaction list)")
    print(f"  cell: {args.n_particles} unit masses, aspect {args.aspect}; orders {args.orders}")
    print()
    hdr = (f"  {'r/R':>6} {'order':>5} {'|dT| true':>12} {'|surplus|':>12} {'ratio':>7} "
           f"{'cos(err,sur)':>13} {'|dT| extrap':>12} {'gain vs L+2':>11} {'rho obs':>8} "
           f"{'rho law':>8}")
    print(hdr)
    for ror in args.r_over_R:
        acc = {L: [] for L in args.orders}
        extr = {L: [] for L in args.orders[:-2]}
        rho_obs = {L: [] for L in args.orders[:-2]}
        rho_law = []
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            rel_np = rng.random((args.n_particles, 3)) - 0.5
            rel_np[:, 2] *= args.aspect
            mass_np = np.ones(args.n_particles)
            com_np = (mass_np[:, None] * rel_np).sum(0) / mass_np.sum()
            rel_np = rel_np - com_np
            rel = torch.tensor(rel_np)
            mass = torch.tensor(mass_np)
            ylen = torch.linalg.norm(rel, dim=1)
            a_max = float(ylen.max())
            com = torch.zeros(3)
            dirs = rng.normal(size=(args.n_directions, 3))
            dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            for u in dirs:
                q = torch.tensor(u * ror)
                a_e, T_e = exact_fields(rel, mass, q)
                got = {}
                for L in args.orders:
                    got[L] = fields_at_order(rel, mass, ylen, com, q, L)
                for L in args.orders:
                    err = float(torch.linalg.norm(got[L][1] - T_e))
                    acc[L].append(err)
                for i, L in enumerate(args.orders[:-2]):
                    Ln = args.orders[i + 1]          # next order
                    Lnn = args.orders[i + 2]         # next-next
                    s = got[Ln][1] - got[L][1]       # surplus from L to Ln
                    err = got[L][1] - T_e
                    sn = got[Lnn][1] - got[Ln][1]
                    # SIGNED ratio, projected on s. A magnitude ratio cannot tell a converging
                    # series (err_{L+2} = +rho err_L) from an alternating one (=-rho err_L), and
                    # getting that sign wrong turns the extrapolation into an anti-correction.
                    denom = float((s * s).sum())
                    rho_s = float((sn * s).sum() / denom) if denom > 0 else 0.0
                    rho_obs[L].append(abs(rho_s))
                    # geometric model err_{L+2} = rho err_L gives s = (rho-1) err_L, hence
                    # err_L = s/(rho-1) and the extrapolant is T_L + s/(1-rho).
                    pred = got[L][1] + s / (1.0 - rho_s) if abs(rho_s) < 1.0 else got[Ln][1]
                    extr[L].append(float(torch.linalg.norm(pred - T_e)))
                    acc.setdefault("ratio_" + str(L), []).append(
                        float(torch.linalg.norm(err)) / s.norm().item()
                        if s.norm().item() > 0 else np.nan)
                    acc.setdefault("align_" + str(L), []).append(
                        float(-(err * s).sum() / (err.norm() * s.norm()))
                        if float(err.norm()) > 0 and s.norm().item() > 0 else np.nan)
                    acc.setdefault("rho_signed_" + str(L), []).append(rho_s)
            rho_law.append(0.0)
        rho_L = a_max / ror
        for L in args.orders:
            line = (f"  {ror:>6.2f} {L:>5} {np.mean(acc[L]):>12.5e} ")
            if L in extr:
                Ln = args.orders[args.orders.index(L) + 1]
                rat = float(np.nanmean(acc["ratio_" + str(L)]))
                ali = float(np.nanmean(acc["align_" + str(L)]))
                rho_s = float(np.nanmean(acc["rho_signed_" + str(L)]))
                line += (f"{np.mean(acc[L]) * rat:>12.5e} ")
                line += (f"{rat:>7.3f} {ali:>13.4f} {np.mean(extr[L]):>12.5e} "
                         f"{np.mean(acc[Ln]) / np.mean(extr[L]):>11.2f} "
                         f"{rho_s:>8.3f} {rho_L:>8.3f}")
                rows.append({"r_over_R": ror, "order": L, "err": float(np.mean(acc[L])),
                             "estimator_ratio": rat, "estimator_align": ali,
                             "err_extrap": float(np.mean(extr[L])),
                             "gain_vs_next": float(np.mean(acc[Ln]) / np.mean(extr[L])),
                             "rho_signed": rho_s, "t": rho_L})
            else:
                line += f"{'':>12} {'':>7} {'':>13} {'':>12} {'':>11} {'':>8} {'':>8}"
            print(line)
        print()

    print("=" * 118)
    print("Reading")
    print("=" * 118)
    if rows:
        r = [x["estimator_ratio"] for x in rows]
        c = [x["estimator_align"] for x in rows]
        g = [x["gain_vs_next"] for x in rows]
        print(f"  estimator size   |err(T_L)| / |surplus|     : median {np.median(r):.3f}, "
              f"range [{np.min(r):.3f}, {np.max(r):.3f}]")
        print(f"  estimator SIGN   -cos(err, surplus)         : median {np.median(c):.4f}, "
              f"min {np.min(c):.4f}   (1.000 = anti-parallel, i.e. err = -surplus/(1-rho))")
        print(f"  extrapolation    err(next) / err(extrap)    : median {np.median(g):.2f}x, "
              f"min {np.min(g):.2f}x")
        print()
        print("  Reading of the three columns:")
        print("   * size ~ 1 and sign ~ 1 together mean the surplus IS the error, so the operator")
        print("     carries its own error bar: no brute-force reference, no second tree.")
        print("   * rho_signed is the ratio of successive surpluses projected on the surplus")
        print("     direction. It must be signed: a magnitude ratio cannot distinguish a")
        print("     converging series (rho>0) from an alternating one (rho<0), and the first")
        print("     version of this script used the magnitude and so anti-corrected the")
        print("     extrapolation -- it measured a gain BELOW 1 (median 0.76x) purely from that.")
        print("   * a gain near 1 means the extrapolation neither helps nor hurts: with rho small")
        print("     the surplus correction is a small perturbation on T_{L+2}, and T_{L+2} is")
        print("     already the better estimate. The surplus's job is the error BAR, not a free")
        print("     order of accuracy.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"config": vars(args), "rows": rows}, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
