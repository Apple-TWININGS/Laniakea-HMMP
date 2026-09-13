"""The true operator constant of the second-derivative lemma.

Why the first attempt at the bound failed
----------------------------------------
Lemma 2 as first written was |grad^2 (r^{-(l+1)} F_l)|_F <= sqrt(3/2)(l+1)(l+2) r^{-(l+3)} sup|F_l|,
with the constant obtained by maximising over x_hat for the *zonal* harmonic
F_l(x_hat) = P_l(x_hat . y_hat). Feeding that lemma the moment Q_l evaluated AT the query
direction is invalid: the Hessian at x_hat is driven by the whole harmonic, and the sup of the
harmonic need not be attained at the query. The first bound script did exactly that and came out
1.4-1.7x BELOW the measured remainder -- a bound that is not a bound.

The fix is to keep the lemma honest about which norm it uses. For any degree-l spherical harmonic
F_l written in a basis orthonormal under dOmega/4pi,

    |grad^2 h_l(x_hat)|_F  <=  Lambda_l * ||F_l||_{L2(dOmega/4pi)} * r^{-(l+3)},
    Lambda_l^2 = sum_m |grad^2 (r^{-(l+1)} Y_lm)|_F^2   (evaluated at any x_hat; rotation invariant)

by Cauchy-Schwarz on the coefficients. Lambda_l does not depend on x_hat, so it is one number per
order, and it is the exact operator norm of the Hessian map on degree-l harmonics. Because
dOmega/4pi is a probability measure, ||F_l|| <= sup|F_l|, so the same Lambda_l also gives the
sup-norm version -- it is simply the honest constant for it.

This script computes Lambda_l by high-accuracy finite differences of h_lm(x) = r^{-(l+1)} Y_lm(x_hat)
for every m at one point, and prints Lambda_l against the zonal value and against two candidate
closed forms.
"""
from __future__ import annotations

import sys

import numpy as np

try:  # scipy >= 1.15
    from scipy.special import sph_harm_y as _sph

    def _Y(l, m, theta, phi):
        return _sph(l, m, theta, phi)
except ImportError:  # older scipy
    from scipy.special import sph_harm as _sph

    def _Y(l, m, theta, phi):
        return _sph(m, l, phi, theta)


def real_ylm_basis(x: np.ndarray, l: int) -> list[float]:
    """A real basis of degree-l harmonics, orthonormal under dOmega.

    scipy's complex Y_lm are orthonormal under dOmega; the real combinations
    {Y_l0, sqrt(2) Re Y_lm, sqrt(2) Im Y_lm : m > 0} inherit that, and the sum of squared
    Hessian norms over this basis is what Lambda_l^2 is defined as (basis independent).
    """
    r = float(np.linalg.norm(x))
    theta = float(np.arccos(np.clip(x[2] / r, -1.0, 1.0)))
    phi = float(np.arctan2(x[1], x[0]))
    out = [float(_Y(l, 0, theta, phi).real)]
    for m in range(1, l + 1):
        y = _Y(l, m, theta, phi)
        out.append(float(np.sqrt(2.0) * y.real))
        out.append(float(np.sqrt(2.0) * y.imag))
    return out


def h_lm(x: np.ndarray, l: int, idx: int) -> float:
    """The idx-th real solid-harmonic term h(x) = |x|^{-(l+1)} Y(x_hat)."""
    r = float(np.linalg.norm(x))
    return real_ylm_basis(x, l)[idx] / r ** (l + 1)


def hessian_fd(f, x: np.ndarray, h: float) -> np.ndarray:
    """Fourth-order central-difference Hessian of a scalar field."""
    n = x.size
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            if i == j:
                e = np.zeros(n)
                e[i] = h
                val = (-f(x + 2 * e) + 16 * f(x + e) - 30 * f(x)
                       + 16 * f(x - e) - f(x - 2 * e)) / (12 * h * h)
            else:
                ei, ej = np.zeros(n), np.zeros(n)
                ei[i], ej[j] = h, h
                val = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * h * h)
            H[i, j] = H[j, i] = val
    return H


def lambda_l(l: int, h: float = 1e-3, x0: np.ndarray | None = None) -> float:
    """Lambda_l = sqrt(sum over the real basis of |grad^2 h|_F^2). Rotation invariant."""
    if x0 is None:
        x0 = np.array([1.0, 0.0, 0.0])
    tot = 0.0
    for idx in range(2 * l + 1):
        H = hessian_fd(lambda z, idx=idx: h_lm(z, l, idx), x0, h)
        tot += float((H * H).sum())
    return float(np.sqrt(tot))


def mu_l(l: int, h: float = 1e-3, x0: np.ndarray | None = None) -> float:
    """Same for the gradient: sqrt(sum over the basis of |grad h|^2)."""
    if x0 is None:
        x0 = np.array([1.0, 0.0, 0.0])
    tot = 0.0
    for idx in range(2 * l + 1):
        g = np.zeros(3)
        for i in range(3):
            e = np.zeros(3)
            e[i] = h
            g[i] = (h_lm(x0 - 2 * e, l, idx) - 8.0 * h_lm(x0 - e, l, idx)
                    + 8.0 * h_lm(x0 + e, l, idx) - h_lm(x0 + 2 * e, l, idx)) / (12.0 * h)
        tot += float((g * g).sum())
    return float(np.sqrt(tot))


# Exact closed forms, derived by contracting the coincident-point kernel with delta and xhat,
# then reading off the operator norm of the map F_l -> (derivative of r^{-(l+1)} F_l).
# In the basis orthonormal under dOmega they are
#     mu_l  = (2l+1) sqrt((l+1)/(4pi))
#     Lam_l = (2l+1) sqrt((l+1)(l+2)(2l+3)/(4pi))
def mu_closed(l: int) -> float:
    return (2 * l + 1) * np.sqrt((l + 1) / (4 * np.pi))


def lam_closed(l: int) -> float:
    return (2 * l + 1) * np.sqrt((l + 1) * (l + 2) * (2 * l + 3) / (4 * np.pi))


def main() -> int:
    print("Exact operator constants of the first- and second-derivative lemmas")
    print()
    x0 = np.array([0.37, -0.81, 0.45])
    x0 /= np.linalg.norm(x0)
    print(f"  evaluation point x0 = {x0} (r = 1); the constants must not depend on it")
    print()
    print(f"  {'l':>3} {'Lambda_l (FD)':>14} {'Lambda_l closed':>16} {'rel err':>10}   "
          f"{'mu_l (FD)':>11} {'mu_l closed':>13} {'rel err':>10}")
    ok = True
    for l in range(0, 13):
        Lfd = lambda_l(l, h=5e-4, x0=x0)
        Mcfd = mu_l(l, h=1e-3, x0=x0)
        Lc, Mc = lam_closed(l), mu_closed(l)
        eL = abs(Lfd - Lc) / Lc
        eM = abs(Mcfd - Mc) / Mc
        ok &= (eL < 1e-4 and eM < 1e-4)
        print(f"  {l:>3} {Lfd:>14.6f} {Lc:>16.6f} {eL:>10.2e}   "
              f"{Mcfd:>11.6f} {Mc:>13.6f} {eM:>10.2e}")
    print()
    print(f"  closed forms confirmed to l=12 at 1e-4: {ok}")
    print()
    print("  Reading. In the basis orthonormal under dOmega the exact operator norms are")
    print("      |grad (r^{-(l+1)} F_l)|      <= mu_l  ||F_l||,  mu_l  = (2l+1) sqrt((l+1)/(4pi))")
    print("      |grad^2 (r^{-(l+1)} F_l)|_F  <= Lam_l ||F_l||,  Lam_l = (2l+1) sqrt((l+1)(l+2)(2l+3)/(4pi))")
    print("  Both grow like l^{3/2} and l^{5/2}... in fact mu_l ~ l^{3/2}, Lam_l ~ 2 l^{5/2}/sqrt(4pi):")
    print("  the Hessian constant is NOT (l+1)(l+2) up to a factor, and the earlier guess")
    print("  sqrt(3/2)(l+1)(l+2) -- obtained by maximising over the ZONAL harmonic only -- is too")
    print("  small for a general harmonic by a factor that grows with l. That is exactly why the")
    print("  first version of the bound came out BELOW the measured remainder.")
    print()
    print("  l=0 sanity: Lam_0 = sqrt(6/(4pi)) = 0.690988 is |grad^2 (1/r)|_F/sqrt(4pi) at r=1,")
    print("  the traceless Hessian of the Newtonian kernel; it is not zero, only its trace is.")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
