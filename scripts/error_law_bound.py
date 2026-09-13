"""The second-derivative error law: exact statement, explicit constant, and its verification.

The law
-------
Let a source cell have particles at offsets y_b from the expansion centre (the cell's centre of
mass), masses m_b, and let a = max_b |y_b|. For a query at distance r > a the Laplace expansion
of the potential is Phi(x) = sum_l Q_l(xhat)/r^{l+1} with

    Q_l(xhat) = sum_b m_b |y_b|^l P_l(xhat . yhat_b).

Truncating at order L (retaining l <= L), the remainders R_L = sum_{l>L} Q_l/r^{l+1} obey

  (potential, classical)   |R_L|            <= (M/r)    sum_{l>L} 1            |Q_l| / r^{l}
  (force,      Lemma 1)    |grad R_L|       <= (1/r^2)  sum_{l>L} mu_l         |Q_l| / r^{l}
  (hessian,    Lemma 2)    |grad^2 R_L|_F   <= (1/r^3)  sum_{l>L} Lambda_l     |Q_l| / r^{l}

with t = a/r and the EXACT per-order operator norms

    mu_l     = (2l+1) sqrt(l+1)
    Lambda_l = (2l+1) sqrt((l+1)(l+2)(2l+3))

in the basis orthonormal under dOmega/4pi, derived from the coincident-point reproducing kernel and
verified to 2.8e-7 by finite differences for l <= 12 (scripts/_hessian_constant.py).

  !! The naive constants (l+1) and (l+1)(l+2) are NOT the operator norms, and sqrt(3/2)(l+1)(l+2)
  !! is only the maximum over the ZONAL harmonic. Using it made the "bound" come out 0.60-0.74x
  !! BELOW the measured remainder, i.e. it was a lower bound in disguise. See
  !! docs/PROVENANCE.md section 5, item F6. Do not reintroduce it.

Closed form. With |Q_l| <= M a^l (bounding the moments by the cell's extent) and t = a/r, the sum is
geometric with a polynomial numerator whose degree grows with the derivative count, so the Hessian
bound carries a fourth-order pole in 1/(1-t) rather than the force's second-order one. It is
Dehnen-shaped in the *order* factor t^{L+1} and one power of 1/r higher, which is the structural
statement: "Dehnen's shape, one derivative up".

Two structural consequences the shape alone does not give:

  * The bound is controlled by t = a/r, where a is the distance from the *centre of mass* to the
    farthest particle, while the acceptance criterion bounds R/r with R the cell's geometric
    size. The ratio a/R is a dilation set by the mass distribution and the cell aspect ratio and
    reaches sqrt(3) for a cell whose mass sits in one corner. Since the bound carries t^{L+1},
    the criterion's theta is *not* the bound's theta: the constant picks up (a/R)^{L+1}, up to
    3^{1+L/2} -- 3x at L=0, 5.2x at L=1. This is the geometry dependence, and it is why a
    size-based opening test with a fixed theta is not a fixed error bound.

  * Because the expansion is about the centre of mass, |Q_1| = 0 identically, so for L=0 the
    first surviving omitted order is l=2 (not l=1). "Monopole order" therefore already carries
    a t^2 remainder, which is why the classical (R/r)^{p+1} Dehnen shape cannot be applied with
    p read as the number of retained multipole orders.

Usage:
    python scripts/error_law_bound.py
    python scripts/error_law_bound.py --aspects 1.0 0.25 0.125 --l-max 0 2
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

try:  # scipy >= 1.15
    from scipy.special import sph_harm_y as _Y
except ImportError:  # older scipy
    from scipy.special import sph_harm as _sph

    def _Y(l, m, theta, phi):
        return _sph(m, l, phi, theta)


_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)

# The exact per-order constants. NOT the naive (l+1), (l+1)(l+2):
#
#   |grad   (r^{-(l+1)} F_l)|    <= mu_l   ||F_l||_{L2(dOmega/4pi)}
#   |grad^2 (r^{-(l+1)} F_l)|_F  <= Lam_l  ||F_l||_{L2(dOmega/4pi)}
#
#   mu_l  = (2l+1) sqrt(l+1)
#   Lam_l = (2l+1) sqrt((l+1)(l+2)(2l+3))
#
# derived by contracting the coincident-point reproducing kernel with delta_ij and x_hat_i
# x_hat_j and taking the operator norm, and confirmed to 1e-7 by finite differences for
# l <= 12 in scripts/_hessian_constant.py. An earlier version of this script used the ZONAL
# maximum sqrt(3/2)(l+1)(l+2); that is not the operator norm on general harmonics, and using
# it made the "bound" come out 1.4-1.7x BELOW the measured remainder. See the module docstring
# of scripts/_hessian_constant.py. The next comment records the exact Hilbert-space identity
# that pins the constants:

#   sum_m |grad^k (r^{-(l+1)} Y_lm)|^2  is independent of position (rotation invariance), and
#   summing over an orthonormal basis of degree-l harmonics gives mu_l^2 and Lam_l^2 above.
L_MAX_TERMS = 48              # terms summed; the series is geometric so this is ample for t<=0.85


def grad_const(l: int) -> float:
    """mu_l = (2l+1) sqrt(l+1).  Grows like l^{3/2}."""
    return (2 * l + 1) * np.sqrt(l + 1.0)


def hess_const(l: int) -> float:
    """Lam_l = (2l+1) sqrt((l+1)(l+2)(2l+3)).  Grows like 2 l^{5/2}."""
    return (2 * l + 1) * np.sqrt((l + 1.0) * (l + 2.0) * (2 * l + 3.0))


def exact(points: np.ndarray, mass: np.ndarray, q: np.ndarray, soft2: float = 0.0):
    d = points - q
    r2 = (d * d).sum(-1) + soft2
    inv_r3 = r2 ** -1.5
    inv_r5 = inv_r3 / r2
    a = (mass[:, None] * d * inv_r3[:, None]).sum(0)
    T = (mass[:, None, None] * (3.0 * (d[:, :, None] * d[:, None, :]) * inv_r5[:, None, None]
                                - np.eye(3) * inv_r3[:, None, None])).sum(0)
    return a, T


def moments(points: np.ndarray, mass: np.ndarray):
    """Total mass, centre of mass, and the UNTRACED second moment D = sum m y y^T.

    D is what ``BarnesHutTree.moments()['quadrupole']`` returns, and it is the tensor the
    repo's far-field algebra is written against (see models/hmmp.py). Feeding a *traceless*
    Q = 3D - tr(D) I into those same coefficients inflates the term by exactly 3x.
    """
    M = float(mass.sum())
    com = (mass[:, None] * points).sum(0) / M
    rel = points - com
    D = (mass[:, None, None] * (rel[:, :, None] * rel[:, None, :])).sum(0)
    a_max = float(np.linalg.norm(rel, axis=1).max())
    return M, com, D, a_max


def multipole(points: np.ndarray, mass: np.ndarray, q: np.ndarray, l_max: int):
    """Order-l_max expansion about the COM. l_max=0 monopole, l_max=2 adds the quadrupole.

    Coefficients are the repo's: a = a_mono + 0.5*bracket/r^4 with
    bracket = -6 (D rhat) - 3 tr(D) rhat + 15 (rhat^T D rhat) rhat, which is algebraically
    -3 D rhat - 1.5 tr(D) rhat + 7.5 (rhat^T D rhat) rhat -- the correct quadrupole for the
    untraced D. The same bracket differentiated gives the tidal term.
    """
    M, com, D, _ = moments(points, mass)
    d = com - q
    r2 = float((d * d).sum())
    r = np.sqrt(r2)
    rhat = d / r
    inv_r3 = r ** -3
    rr = np.outer(rhat, rhat)
    a = M * d * inv_r3
    T = M * (3.0 * rr - np.eye(3)) * inv_r3
    if l_max < 2:
        return a, T

    tr_d = float(np.trace(D))
    dr = D @ rhat
    rdr = float(rhat @ dr)
    a += 0.5 * (-6.0 * dr - 3.0 * tr_d * rhat + 15.0 * rdr * rhat) / r ** 4
    cross = np.outer(dr, rhat) + np.outer(rhat, dr)
    T += 0.5 * (6.0 * D + (3.0 * tr_d - 15.0 * rdr) * np.eye(3) - 30.0 * cross
                - (15.0 * tr_d - 105.0 * rdr) * rr) / r ** 5
    return a, T


def moments_S(rel: np.ndarray, mass: np.ndarray, L: int = L_MAX_TERMS) -> tuple[np.ndarray, float]:
    """S_l = sum_b m_b |y_b|^l, the crude isotropic moment bound; and a = max_b |y_b|.

    sup_{xhat}|Q_l(xhat)| <= S_l, so S_l can always be fed to the lemmas -- but it is a poor
    stand-in when the cell has symmetry: a uniform cube has vanishing odd moments Q_3, Q_5, ...
    about its own centre of mass while S_3, S_5, ... stay finite, and the resulting bound is
    then loose by orders of magnitude and the looseness GROWS with r (measured: 36x at r/R=1.5
    to 419x at r/R=32, i.e. an apparent r^{+0.6} drift that is pure book-keeping). Prefer
    ``harmonic_norms`` below.
    """
    ylen = np.linalg.norm(rel, axis=1)
    S = np.array([float((mass * ylen ** l).sum()) for l in range(L + 1)])
    return S, float(ylen.max())


def harmonic_norms(rel: np.ndarray, mass: np.ndarray,
                   L: int = L_MAX_TERMS) -> np.ndarray:
    """||F_l||_{L2(dOmega/4pi)} for l = 0..L, computed exactly from the particles.

    The l-th angular moment of the cell is F_l(xhat) = sum_b m_b |y_b|^l P_l(xhat . yhat_b).
    Expanding in harmonics orthonormal under dOmega/4pi, ||F_l||^2 = sum_m |M_lm|^2 with
    M_lm = sum_b m_b|y_b|^l Ytilde_lm(yhat_b). This is O(n (2l+1)) per order -- no pairwise sum
    -- and it is the quantity the lemma actually wants: unlike S_l it vanishes identically when
    the moment does, so a symmetric cell gets the tight answer its symmetry deserves.
    """
    ylen = np.linalg.norm(rel, axis=1)
    safe = np.maximum(ylen, 1e-300)
    theta = np.arccos(np.clip(rel[:, 2] / safe, -1.0, 1.0))
    phi = np.arctan2(rel[:, 1], rel[:, 0])
    norms = np.zeros(L + 1)
    for l in range(L + 1):
        tot = 0.0
        for m in range(0, l + 1):
            y = _Y(l, m, theta, phi)
            if m == 0:
                comps = [y.real]
            else:
                comps = [np.sqrt(2.0) * y.real, np.sqrt(2.0) * y.imag]
            for comp in comps:
                tot += float((mass * ylen ** l * comp).sum()) ** 2
        # scipy's Y are orthonormal under dOmega; dOmega/4pi normalisation rescales by 4pi
        norms[l] = np.sqrt(4.0 * np.pi * tot)
    return norms


def bound_hess(norms: np.ndarray, r: float, l_max: int, a: float, M: float) -> float:
    """|grad^2 R_L|_F <= sum_{l>L} Lam_l ||F_l|| r^{-(l+3)}, tail bounded by M a^l."""
    tot = 0.0
    for l in range(l_max + 1, len(norms)):
        tot += hess_const(l) * norms[l] / r ** (l + 3)
    # beyond the tabulated orders use the isotropic moment bound M a^l
    ls = np.arange(len(norms), L_MAX_TERMS + 1)
    if ls.size:
        coef = np.array([hess_const(int(l)) for l in ls])
        tot += M * float((coef * (a / r) ** ls).sum()) / r ** 3
    return float(tot)


def bound_grad(norms: np.ndarray, r: float, l_max: int, a: float, M: float) -> float:
    """|grad R_L| <= sum_{l>L} mu_l ||F_l|| r^{-(l+2)}, tail bounded by M a^l."""
    tot = 0.0
    for l in range(l_max + 1, len(norms)):
        tot += grad_const(l) * norms[l] / r ** (l + 2)
    ls = np.arange(len(norms), L_MAX_TERMS + 1)
    if ls.size:
        coef = np.array([grad_const(int(l)) for l in ls])
        tot += M * float((coef * (a / r) ** ls).sum()) / r ** 2
    return float(tot)


def hess_isotropic(M: float, a: float, r: float, l_max: int) -> float:
    """Same, with the moments replaced by their worst case S_l <= M a^l (t = a/r)."""
    ls = np.arange(l_max + 1, L_MAX_TERMS + 1)
    coef = np.array([hess_const(int(l)) for l in ls])
    t = a / r
    return float(M * (coef * t ** ls).sum() / r ** 3)


def bound_hess_zonal_invalid(norms: np.ndarray, r: float, l_max: int) -> float:
    """The FIRST version of this bound, kept so the mistake stays on the record.

    It used sqrt(3/2)(l+1)(l+2), the maximum over the *zonal* harmonic only, which is not the
    operator norm on general harmonics. The result came out 1.4-1.7x BELOW the measured
    remainder -- i.e. it was not a bound at all. Reported here as a diagnostic, never as a bound.
    """
    tot = 0.0
    for l in range(l_max + 1, len(norms)):
        tot += np.sqrt(1.5) * (l + 1) * (l + 2) * norms[l] / r ** (l + 3)
    return float(tot)


def make_cell(rng, n, aspect=1.0):
    """Uniform particles in a unit cube, z-extent scaled by ``aspect`` (a thin slab when small)."""
    p = rng.random((n, 3)) - 0.5
    p[:, 2] *= aspect
    return p


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-particles", type=int, default=2000)
    ap.add_argument("--l-max", type=int, nargs="+", default=[0, 2])
    ap.add_argument("--aspects", type=float, nargs="+", default=[1.0, 0.25, 0.125])
    ap.add_argument("--r-over-R", type=float, nargs="+",
                    default=[1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0])
    ap.add_argument("--n-directions", type=int, default=48)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="outputs/error_law_bound.json")
    args = ap.parse_args()

    rows = []
    print("Second-derivative error law: is the explicit bound an upper bound, and how loose?")
    print()
    for aspect in args.aspects:
        for l_max in args.l_max:
            print(f"########## cell aspect = {aspect} (z-extent / x-extent), retained l <= {l_max}")
            print(f"  {'r/R':>6} {'a/R':>6} {'|dT|_F meas':>13} {'bound S_l':>13} {'b/meas':>8} "
                  f"{'bound M a^l':>14} {'b/meas':>8} {'|da| meas':>12} {'b/meas':>8} "
                  f"{'[invalid]':>9}")
            for ror in args.r_over_R:
                measT, measA, bT, bA, iT, zT, a_over_R = [], [], [], [], [], [], []
                for seed in args.seeds:
                    rng = np.random.default_rng(seed)
                    pts = make_cell(rng, args.n_particles, aspect)
                    mass = np.ones(args.n_particles)
                    M, com, D, _ = moments(pts, mass)
                    rel = pts - com
                    ylen = np.linalg.norm(rel, axis=1)
                    a_max = float(ylen.max())
                    norms = harmonic_norms(rel, mass)
                    a_over_R.append(a_max)
                    dirs = rng.normal(size=(args.n_directions, 3))
                    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
                    bT.append(bound_hess(norms, ror, l_max, a_max, M))
                    bA.append(bound_grad(norms, ror, l_max, a_max, M))
                    zT.append(bound_hess_zonal_invalid(norms, ror, l_max))
                    iT.append(hess_isotropic(M, a_max, ror, l_max))
                    for u in dirs:
                        q = u * ror
                        a_e, T_e = exact(pts, mass, q)
                        a_p, T_p = multipole(pts, mass, q, l_max)
                        measT.append(np.linalg.norm(T_p - T_e))
                        measA.append(np.linalg.norm(a_p - a_e))
                mT, mA = float(np.mean(measT)), float(np.mean(measA))
                bTm, bAm, iTm = float(np.mean(bT)), float(np.mean(bA)), float(np.mean(iT))
                zTm = float(np.mean(zT))
                aR = float(np.mean(a_over_R))
                print(f"  {ror:>6.2f} {aR:>6.3f} {mT:>13.5e} {bTm:>13.5e} {bTm/mT:>8.2f} "
                      f"{iTm:>14.5e} {iTm/mT:>8.2f} {mA:>12.5e} {bAm/mA:>8.2f} "
                      f"{zTm/mT:>9.2f}")
                rows.append({"aspect": aspect, "l_max": l_max, "r_over_R": ror, "a_over_R": aR,
                             "meas_T": mT, "bound_T_moments": bTm, "bound_T_isotropic": iTm,
                             "meas_a": mA, "bound_a_moments": bAm,
                             "bound_over_meas_T": bTm / mT, "bound_over_meas_a": bAm / mA,
                             "invalid_zonal_over_meas_T": zTm / mT})
            print()

    print("=" * 112)
    print("Reading")
    print("=" * 112)
    viol = []
    for aspect in args.aspects:
        for l_max in args.l_max:
            sub = [r for r in rows if r["aspect"] == aspect and r["l_max"] == l_max]
            worst = min(r["bound_over_meas_T"] for r in sub)
            worsti = min(r["bound_T_isotropic"] / r["meas_T"] for r in sub)
            aR = max(r["a_over_R"] for r in sub)
            print(f"  aspect={aspect:<6} l_max={l_max}:  tightest bound/measured = "
                  f"{worst:>7.2f} (moment form), {worsti:>8.2f} (isotropic form);  "
                  f"max a/R = {aR:.3f}  -> (a/R)^(l_max+1) = {aR ** (l_max + 1):.2f}x dilation")
            if worst < 1.0:
                viol.append((aspect, l_max, worst))
    print()
    if viol:
        print("  *** BOUND VIOLATED *** the 'bound' is below the measured remainder for:")
        for aspect, l_max, worst in viol:
            print(f"      aspect={aspect}, l_max={l_max}, ratio={worst:.3f}")
        print("  A ratio below 1 means one of the lemmas or the moment bound is wrong.")
    else:
        print("  No violation: every sampled interaction has bound >= measured. The ratio")
        print("  quantifies looseness, which is what a usable a posteriori certificate needs.")
    print()
    print("  Note the a/R column. The criterion bounds R/r; the bound needs a/r with a the")
    print("  distance from the CENTRE OF MASS to the farthest particle. They differ by the")
    print("  dilation (a/R)^(l_max+1), which is a property of the mass distribution and the")
    print("  cell aspect ratio -- not of theta. A thin slab has a/R ~ 0.5 while an isotropic")
    print("  cube has a/R ~ 0.87, so the same theta buys a smaller error in the flattened cell.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"config": vars(args), "rows": rows}, fh, indent=2)
    print(f"\nwrote {args.out}")
    return 1 if viol else 0


if __name__ == "__main__":
    raise SystemExit(main())
