"""R1 feasibility test -- how accurately must you know the Hessian?

The question
------------
R1 proposes turning the missing second-derivative (Hessian) error law for hierarchical multipole
solvers into a *preconditioner-accuracy specification* for high-dimensional field-level inference.
The chain is: at 10^6 dimensions the sampler's mass matrix / preconditioner sets its performance;
HMC's step size and therefore its efficiency are governed by the condition number of the
preconditioned Hessian; so "how accurately must the Hessian be known?" is a real design question.

**This script asks the question that decides whether R1 has legs at all.** If a sampler tolerates a
Hessian error far larger than any opening-angle setting actually produces, then the error law is
irrelevant to sampler design, R1 is empty, and it should be abandoned cheaply.

Setup -- isomorphic to field-level inference
--------------------------------------------
A Gaussian posterior with the same block structure as a field-level inference problem:

    A = C_prior^{-1} + (1/sigma^2) M^T M

  * ``C_prior`` is the cosmological prior on the field: **diagonal in Fourier space**, with a
    power-law-with-turnover spectrum. Dense in real space.
  * the likelihood term is **diagonal in real space** (observe the field plus white noise).

That cross-structure is exactly why the Hessian is hard to precondition and why its spectrum spans
decades -- the same reason a real field-level inference needs a mass matrix at all.

Two perturbations, because the *shape* of the error matters, not just its size:

  * ``random``  -- A + eps*||A||_F/sqrt(N) * G, G symmetric with unit-variance entries. A generic
    error, the pessimistic case.
  * ``band``    -- A + the mid-band (in Fourier space) component of A, scaled so the resulting
    relative Frobenius error is eps. This is the shape a truncated multipole expansion produces:
    a hierarchy gets the long range right and misestimates the middle.

Metrics
-------
  * ``cond(M^{-1/2} A M^{-1/2})`` -- the preconditioned condition number. This is the mechanistic
    link: leapfrog stability requires ``eps_step <~ 2/sqrt(kappa)``, so ESS per gradient scales
    roughly as ``1/sqrt(kappa)``.
  * ESS per gradient evaluation from an actual HMC run at a step size tuned to a fixed acceptance,
    which confirms (or refutes) the kappa prediction.

Usage:
    python scripts/r1_hessian_tolerance.py --n 32 --steps 3000
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)


def fourier_power(n: int, box: float, k_turn: float) -> tuple[np.ndarray, np.ndarray]:
    """Cosmological-ish P(k) on an n x n periodic grid.

    ``P(k) = (k^2 + k_turn^2)^(-0.6)``: a power law with a smooth large-scale cutoff, so the
    precision ``1/P`` stays finite at k -> 0 (a pure power law would make the prior infinitely
    stiff on the largest scales and the condition number meaningless).
    """
    kx = 2.0 * np.pi * np.fft.fftfreq(n, d=box / n)
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    k = np.sqrt(KX ** 2 + KY ** 2)
    pk = (k ** 2 + k_turn ** 2) ** -0.6
    return pk.ravel(), k.ravel()


def circulant_from_kernel(first: np.ndarray, n: int) -> np.ndarray:
    """Dense matrix of the 2-D circulant operator whose kernel is ``first`` (n x n).

    ``A[i1*n+i2, j1*n+j2] = first[(i1-j1) % n, (i2-j2) % n]``. This is the real-space form of
    ``F^* diag(c) F`` for a Fourier-diagonal operator: dense, symmetric, and circulant.
    """
    N = n * n
    A = np.empty((N, N), dtype=np.float64)
    off = np.arange(n)
    for i1 in range(n):
        ri = (i1 - off) % n
        for i2 in range(n):
            ci = (i2 - off) % n
            A[i1 * n + i2] = first[np.ix_(ri, ci)].ravel()
    return A


def build_hessian(n: int, box: float = 100.0, dyn: float = 1.0e4,
                  p: float = 4.0) -> tuple[np.ndarray, float]:
    """``A = C_prior^{-1} + I/sigma^2`` -- the field-level-inference Hessian.

    The prior is diagonal in Fourier space and therefore **dense/circulant in real space**; the
    likelihood is **diagonal in real space**. That cross-structure is what makes the Hessian hard to
    precondition, and it is the same reason a real field-level inference needs a mass matrix.

    ``dyn`` sets the dynamic range of the prior precision across the band, i.e. roughly the
    condition number of the result. This matters: with a mildly conditioned Hessian (cond ~ 10) even
    the identity is a fine preconditioner and the question "how well must you know it" is vacuous.
    Field-level inference at 10^6 dimensions operates with condition numbers of 10^6 and up, which is
    why a mass matrix is needed at all. The default ``dyn = 1e4`` puts the experiment in the regime
    where preconditioning actually buys something.

    Returns ``(A, k_max)``.
    """
    kx = 2.0 * np.pi * np.fft.fftfreq(n, d=box / n)
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    k = np.sqrt(KX ** 2 + KY ** 2)
    k_max = float(k.max())
    kn = k / k_max                                   # in [0, 1]
    cinv = 1.0 + (dyn - 1.0) * kn ** p               # prior precision spans 1 .. dyn
    kernel = np.fft.ifft2(cinv).real * (n * n)
    A = circulant_from_kernel(kernel, n)
    A = 0.5 * (A + A.T)
    A += np.eye(n * n)                                # likelihood, 1/sigma^2 with sigma = 1
    return A, k_max


def midband_component(n: int, A: np.ndarray, k_lo: float, k_hi: float,
                      box: float = 100.0) -> np.ndarray:
    """The part of A in the Fourier band ``[k_lo, k_hi)``, i.e. ``B = P A P``.

    This is the shape of error a truncated multipole expansion produces: a hierarchy gets the long
    range right and misestimates the middle. ``k_lo``/``k_hi`` are absolute wavenumbers; pass
    fractions of ``k_max`` scaled by the caller.
    """
    N = n * n
    kx = 2.0 * np.pi * np.fft.fftfreq(n, d=box / n)
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    k = np.sqrt(KX ** 2 + KY ** 2)
    mask = ((k >= k_lo) & (k < k_hi)).astype(np.float64).ravel()

    # Apply the band mask on both sides: B = P A P with P = F^* diag(mask) F, in matrix form.
    def apply_P(M):
        """P @ M, column by column: transform, mask, inverse transform."""
        out = np.empty_like(M)
        for c in range(M.shape[1]):
            f = np.fft.fft2(M[:, c].reshape(n, n)).ravel() * mask
            out[:, c] = np.fft.ifft2(f.reshape(n, n)).real.ravel()
        return out

    B = apply_P(A)
    B = apply_P(B.T).T          # (P A)^T P^T -> P A P, symmetric because P and A are
    B = 0.5 * (B + B.T)
    return B


def matched_scale(A: np.ndarray, B: np.ndarray, eps: float) -> float:
    """Scale for B so that ||scale*B||_F / ||A||_F == eps."""
    nb = np.linalg.norm(B, "fro")
    if nb == 0:
        return 0.0
    return eps * np.linalg.norm(A, "fro") / nb


def precond_kappa(A: np.ndarray, M: np.ndarray) -> float:
    """cond(M^{-1/2} A M^{-1/2}), the quantity that sets HMC's usable step size."""
    w, V = np.linalg.eigh(M)
    w = np.clip(w, 1e-300, None)
    Whalf = V @ np.diag(w ** -0.5) @ V.T
    C = Whalf @ A @ Whalf
    ev = np.linalg.eigvalsh(0.5 * (C + C.T))
    ev = np.clip(ev, 1e-300, None)
    return float(ev.max() / ev.min())


def ess_estimate(x: np.ndarray, max_lag: int | None = None) -> float:
    """Integrated-autocorrelation-time ESS of a scalar chain.

    **Guard against the saturation trap.** An earlier version returned ``n`` when the chain was
    constant, because the centred variance vanishes. That makes a *stuck* chain score as a
    *perfect* one -- and a broken preconditioner is exactly what makes a chain stuck. A constant
    chain now scores 1, which is the truth.
    """
    x = np.asarray(x, dtype=np.float64)
    x = x - x.mean()
    n = len(x)
    if n < 10:
        return float(n)
    var = np.dot(x, x) / n
    if var <= 1e-300:
        return 1.0                       # constant chain: no information, not n
    if max_lag is None:
        max_lag = min(n // 4, 2000)
    ac = np.empty(max_lag)
    for lag in range(max_lag):
        ac[lag] = np.dot(x[: n - lag], x[lag:]) / ((n - lag) * var)
    # Sokal's window: sum until the autocorrelation first goes non-positive
    tau = 1.0
    for lag in range(1, max_lag):
        if ac[lag] <= 0.0:
            break
        tau += 2.0 * ac[lag]
    return float(n / max(tau, 1.0))


def hmc(A: np.ndarray, M: np.ndarray, n_steps: int, step: float, n_leap: int,
        seed: int = 0) -> dict:
    """HMC on the Gaussian target with precision A and mass matrix M.

    ESS is measured on a **fixed random projection** of the state, not on the potential energy. The
    energy trace is the same trap as above: it is flat whether the chain is stuck or mixing.
    """
    N = A.shape[0]
    rng = np.random.default_rng(seed)
    Minv = np.linalg.inv(M)
    L = np.linalg.cholesky(Minv)
    x = np.zeros(N)
    v = rng.standard_normal(N)
    v /= np.linalg.norm(v)
    proj_chain = np.empty(n_steps)
    accepted = 0
    n_grad = 0
    for t in range(n_steps):
        p0 = L @ rng.standard_normal(N)
        p = p0.copy()
        x_new = x.copy()
        p -= 0.5 * step * (A @ x_new)
        n_grad += 1
        for _ in range(n_leap - 1):
            x_new += step * (Minv @ p)
            p -= step * (A @ x_new)
            n_grad += 1
        x_new += step * (Minv @ p)
        p -= 0.5 * step * (A @ x_new)
        n_grad += 1
        p = -p  # momentum flip
        H0 = 0.5 * p0 @ (Minv @ p0) + 0.5 * x @ (A @ x)
        H1 = 0.5 * p @ (Minv @ p) + 0.5 * x_new @ (A @ x_new)
        if np.log(rng.random()) < (H0 - H1):
            x = x_new
            accepted += 1
        proj_chain[t] = x @ v
    e = ess_estimate(proj_chain)
    return {"accept": accepted / n_steps, "ess": e, "n_grad": n_grad, "ess_per_grad": e / n_grad}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32, help="grid is n x n, so N = n^2")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--leap", type=int, default=8)
    ap.add_argument("--dyn", type=float, default=1.0e4,
                    help="dynamic range of the prior precision, i.e. roughly cond(A). Field-level "
                         "inference at 10^6 dimensions runs at 10^6 and up; a mildly conditioned "
                         "Hessian makes the question vacuous because identity is already a good "
                         "preconditioner.")
    ap.add_argument("--band", type=float, nargs=2, default=[0.15, 0.50],
                    help="mid-band bounds as fractions of k_max")
    ap.add_argument("--kfracs", type=float, nargs="+",
                    default=[1.0, 0.8, 0.6, 0.4, 0.25, 0.15, 0.08, 0.04],
                    help="k_c / k_max for the truncated-prior preconditioner; 1.0 is the exact "
                         "Hessian")
    ap.add_argument("--target-accept", type=float, default=0.65,
                    help="step size is tuned to this acceptance, rather than derived from kappa: "
                         "a chain that cannot move has a flat energy trace, so an energy-based ESS "
                         "looks BETTER the more broken the preconditioner is")
    ap.add_argument("--out", default="outputs/r1_hessian_tolerance.json")
    args = ap.parse_args()

    n = args.n
    N = n * n
    print(f"R1 feasibility: field-level-inference Hessian, grid {n}x{n} (N={N})")
    A, k_max = build_hessian(n, dyn=args.dyn)
    ev = np.linalg.eigvalsh(A)
    print(f"  A: cond = {ev.max()/ev.min():.3e}   eigenvalues {ev.min():.3e} .. {ev.max():.3e}")
    print(f"  A is dense in real space (prior is Fourier-diagonal, likelihood real-diagonal)")
    kap_id = precond_kappa(A, np.eye(N) * float(np.mean(np.diag(A))))
    print(f"  preconditioned cond with a scaled identity mass matrix: {kap_id:.3e}  "
          f"(this is the baseline a sampler faces without a Hessian)")

    # ------------------------------------------------------------------ sweep
    # The perturbation is a physical one, not a random matrix. A hierarchical solver cannot
    # represent structure below its cell scale, so its Hessian is accurate in the low-k band and
    # decays above it. Truncating the prior precision above ``k_c`` models exactly that, keeps the
    # preconditioner positive definite, and gives a monotone one-parameter family.
    print("The perturbation: truncate the prior precision above k_c, i.e. a solver that cannot")
    print("represent structure below its cell scale. k_frac = k_c / k_max.")
    print()
    print(f"  {'k_frac':>7} {'rel err':>9} {'kappa':>11} | {'accept':>8} {'step':>9} "
          f"{'ESS(x)':>8} {'ESS/grad':>10} {'vs exact':>9}")
    kx = 2.0 * np.pi * np.fft.fftfreq(n, d=100.0 / n)
    KX, KY = np.meshgrid(kx, kx, indexing="ij")
    KABS = np.sqrt(KX ** 2 + KY ** 2)

    rows = []
    base_ess_grad = None
    # step sizes must bracket the stiffness of A, not an arbitrary range: with lambda_max ~ 1e6 a
    # step of 0.2 is unstable at every preconditioner and every arm would report acceptance 0.
    lam_max = float(ev.max())
    probe = [k * 0.9 / np.sqrt(lam_max) for k in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)]
    cinv_diag = None
    for k_frac in args.kfracs:
        mask = (KABS <= k_frac * k_max).astype(np.float64)
        # M = P A P + I with P the low-k projector. A's prior part is circulant(cinv), so masking
        # cinv in Fourier space IS P A P -- building the projector itself instead (an earlier bug)
        # gives ||M - A||/||A|| = 1 for every k_frac.
        kernel = np.fft.ifft2(cinv * mask).real * (n * n)
        M = circulant_from_kernel(kernel, n)
        M = 0.5 * (M + M.T) + np.eye(N)          # same likelihood term, low-k prior only
        rel = float(np.linalg.norm(M - A, "fro") / np.linalg.norm(A, "fro"))
        kap = precond_kappa(A, M)
        best = None
        for step in probe:
            r = hmc(A, M, max(400, args.steps // 6), step, args.leap, seed=1)
            if best is None or abs(r["accept"] - args.target_accept) < abs(best[1]["accept"]
                                                                            - args.target_accept):
                best = (step, r)
        step, _ = best
        r = hmc(A, M, args.steps, step, args.leap, seed=1)
        if base_ess_grad is None:
            base_ess_grad = r["ess_per_grad"]
        print(f"  {k_frac:>7.2f} {rel:>9.4f} {kap:>11.3e} | {r['accept']:>8.4f} {step:>9.2e} "
              f"{r['ess']:>8.0f} {r['ess_per_grad']:>10.5f} "
              f"{r['ess_per_grad']/max(base_ess_grad,1e-30):>9.4f}")
        rows.append({"k_frac": k_frac, "rel_err": rel, "kappa": kap, "accept": r["accept"],
                     "step": step, "ess": r["ess"], "ess_per_grad": r["ess_per_grad"],
                     "rel_ess_per_grad": r["ess_per_grad"] / max(base_ess_grad, 1e-30)})
    print()

    print("=" * 96)
    print("Reading")
    print("=" * 96)
    base = rows[0]["ess_per_grad"]
    knee = None
    for r in rows:
        if r["ess_per_grad"] < 0.5 * base and knee is None:
            knee = r
            break
    if knee is not None:
        print(f"  ESS/grad halves at relative Hessian error {knee['rel_err']:.3f} "
              f"(k_frac = {knee['k_frac']:.2f}), where kappa = {knee['kappa']:.3e}")
    else:
        print(f"  ESS/grad does NOT halve anywhere in the swept range "
              f"(worst relative Hessian error {rows[-1]['rel_err']:.3f}, "
              f"kappa {rows[-1]['kappa']:.3e})")
    idk = precond_kappa(A, np.eye(N) * float(np.mean(np.diag(A))))
    print(f"  for reference: kappa with a scaled identity mass matrix = {idk:.3e}")
    print()
    print("  Compare the relative Hessian error at the knee with the error a hierarchical")
    print("  multipole solver actually produces in the Hessian at its operating point. If that")
    print("  error is far below the knee, R1 has nothing to say about sampler design.")
    print()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"n": n, "N": N, "dyn": args.dyn, "kfracs": args.kfracs,
                   "target_accept": args.target_accept, "rows": rows,
                   "kappa_identity": idk}, fh, indent=2)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
