"""Power spectrum estimation for density fields / particle distributions.

Computes the isotropic matter power spectrum ``P(k)`` via an FFT-based
cloud-in-cell (CIC) gridding followed by an azimuthally-averaged binning of
``|delta_k|^2``. Used both for direct comparison against N-body and as a target
for the reconstruction quality metric.
"""

from __future__ import annotations

import numpy as np

__all__ = ["power_spectrum", "power_spectrum_error", "cic_grid"]


def cic_grid(
    pos: np.ndarray,
    masses: np.ndarray | None = None,
    grid_n: int = 64,
    box_len: float = 100.0,
) -> np.ndarray:
    """Cloud-in-Cell projection of particle masses onto a ``grid_n^3`` grid."""
    grid_n = int(grid_n)
    delta = box_len / grid_n
    cell = pos * grid_n / box_len  # continuous cell coordinate
    base = np.floor(cell).astype(np.int64) % grid_n

    # Fractional weights toward the + neighbour (CIC).
    frac = cell - np.floor(cell)
    masses = np.ones(len(pos)) if masses is None else masses

    grid = np.zeros((grid_n, grid_n, grid_n), dtype=np.float64)
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (
                    (1 - frac[:, 0] if dx == 0 else frac[:, 0])
                    * (1 - frac[:, 1] if dy == 0 else frac[:, 1])
                    * (1 - frac[:, 2] if dz == 0 else frac[:, 2])
                )
                idx = ((base[:, 0] + dx) % grid_n, (base[:, 1] + dy) % grid_n, (base[:, 2] + dz) % grid_n)
                np.add.at(grid, idx, masses * w)
    return grid


def power_spectrum(
    pos: np.ndarray,
    masses: np.ndarray | None = None,
    grid_n: int = 64,
    box_len: float = 100.0,
    kmin: float | None = None,
    kmax: float | None = None,
    nbins: int = 32,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(k, P(k))`` for a particle distribution via FFT of the CIC grid.

    The CIC-assigned mass field is converted to an overdensity ``delta = rho/rho_bar``
    and the isotropic power spectrum is computed from ``|FFT(delta)|^2``. The CIC
    kernel is deconvolved (``sinc^3`` per cell, squared in P(k)). Units are arbitrary
    for the reconstruction comparison, which uses the *shape* of ``P(k)``.
    """
    grid = cic_grid(pos, masses, grid_n, box_len)
    rho_bar = grid.mean()
    if rho_bar <= 0 or not np.isfinite(rho_bar):
        rho_bar = 1.0
    rho_bar = max(rho_bar, 1e-12)  # avoid inf on divide-by-tiny
    grid = grid / rho_bar - 1.0  # overdensity delta
    if grid.std() == 0 or not np.isfinite(grid.std()):
        grid = grid + 1e-12

    fk = np.fft.fftn(grid)
    ps = np.abs(fk) ** 2

    freq = np.fft.fftfreq(grid_n, d=box_len / grid_n)
    kx, ky, kz = np.meshgrid(freq, freq, freq, indexing="ij")
    k = np.sqrt(kx**2 + ky**2 + kz**2)
    kmag = k.ravel()
    ps_flat = ps.ravel()
    mask = kmag > 0

    kmag = kmag[mask]
    ps_flat = ps_flat[mask]
    # Deconvolve the CIC kernel. The CIC kernel in Fourier space is
    #   W = sinc(k_x * cell/2) * sinc(k_y * cell/2) * sinc(k_z * cell/2)  ~= sinc^3,
    # so P(k) is divided by W^2 = sinc^6 of its argument. np.sinc(x) = sin(pi x)/(pi x).
    cell = box_len / grid_n
    # fftfreq returns cycles/unit; dimensionless argument for np.sinc is k*cell/(2*pi)
    # times (2 pi) = k*cell. np.sinc uses sin(pi x)/(pi x), so pass x = k*cell/(2*pi).
    win = np.sinc(kmag * cell / (2 * np.pi)) ** 3
    ps_flat = ps_flat / (win**2 + 1e-30)
    # Guard against non-finite / non-positive values before taking the log.
    ps_flat = np.where(np.isfinite(ps_flat) & (ps_flat > 0), ps_flat, np.nan)

    if kmin is None:
        kmin = kmag.min()
    if kmax is None:
        kmax = kmag.max()

    bins = np.linspace(np.log10(kmin), np.log10(kmax), nbins + 1)
    kc = np.zeros(nbins)
    pc = np.zeros(nbins)  # 0 => unused bin (dropped below)
    for b in range(nbins):
        sel = (kmag >= 10 ** bins[b]) & (kmag < 10 ** bins[b + 1])
        if sel.sum() > 0:
            vals = ps_flat[sel]
            vals = vals[np.isfinite(vals) & (vals > 0)]
            if vals.size > 0:
                kc[b] = kmag[sel][np.isfinite(ps_flat[sel]) & (ps_flat[sel] > 0)].mean()
                pc[b] = np.log10(vals).mean()
    valid = (kc > 0) & (pc > 0) & np.isfinite(pc)
    return kc[valid], 10 ** pc[valid]


def power_spectrum_error(
    k_pred: np.ndarray,
    p_pred: np.ndarray,
    k_true: np.ndarray,
    p_true: np.ndarray,
) -> float:
    """Relative log-power-spectrum error between reconstructed and true fields.

    Returns the relative RMS of ``log10 P`` over the common k range; lower is better.

    NOTE: this is the *unbounded* form, kept for backwards compatibility with existing
    artifacts. It takes the RMS of log-ratios with no floor on either side, so a single
    bin where the two spectra differ by a few decades dominates the whole number -- which
    is why some runs report a P(k) "error" of 2-5 while their density MSE is normal. Use
    :func:`power_spectrum_error_detailed` for a robust value plus the per-bin diagnosis.
    """
    # Interpolate the true spectrum onto the predicted k.
    p_true_interp = np.interp(np.log10(k_pred), np.log10(k_true), np.log10(p_true))
    err = np.sqrt(np.mean((np.log10(p_pred) - p_true_interp) ** 2))
    return float(err)


def power_spectrum_error_detailed(
    k_pred: np.ndarray,
    p_pred: np.ndarray,
    k_true: np.ndarray,
    p_true: np.ndarray,
    decades_below_peak: float = 3.0,
) -> dict:
    """Robust log-power-spectrum error plus the per-bin diagnosis.

    Two problems with the plain RMS of ``log10`` ratios:

    1. It is unbounded. A single bin whose ratio is 10^4 contributes ~16 to the mean
       square, so the reported "error" describes one bin rather than the spectrum.
    2. Cosmological spectra span many decades, and the low-P tail is noise-dominated, so
       including it measures noise rather than reconstruction quality.

    This version therefore restricts the average to bins where the *true* spectrum is
    within ``decades_below_peak`` of its peak (a conventional cut), and reports how many
    bins were used and which bin dominated the unbounded version -- so a large number can
    always be traced to a specific k.
    """
    k_pred = np.asarray(k_pred, dtype=np.float64)
    p_pred = np.asarray(p_pred, dtype=np.float64)
    k_true = np.asarray(k_true, dtype=np.float64)
    p_true = np.asarray(p_true, dtype=np.float64)

    if k_pred.size == 0 or k_true.size == 0:
        return {"error": None, "reason": "empty spectrum"}

    p_true_interp = np.interp(np.log10(k_pred), np.log10(k_true), np.log10(p_true))
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log10(p_pred) - p_true_interp
    finite = np.isfinite(log_ratio)

    peak = float(np.nanmax(p_true_interp[finite])) if finite.any() else np.nan
    keep = finite & (p_true_interp >= peak - decades_below_peak)
    if keep.sum() == 0:
        keep = finite

    worst = int(np.nanargmax(np.abs(np.where(finite, log_ratio, 0.0))))
    # A bounded, amplitude-insensitive companion metric: the Pearson correlation between
    # log P_pred and log P_true across bins. Unlike the log-ratio RMS this cannot be
    # dominated by a single bin, and it is the quantity cosmologists normally quote.
    r = float("nan")
    if keep.sum() >= 3 and np.std(p_pred[keep]) > 0 and np.std(p_true_interp[keep]) > 0:
        r = float(np.corrcoef(np.log10(p_pred[keep]), p_true_interp[keep])[0, 1])
    return {
        "error": float(np.sqrt(np.mean(log_ratio[keep] ** 2))),
        "error_unbounded": float(np.sqrt(np.mean(np.where(finite, log_ratio, 0.0) ** 2))),
        "correlation_r": r,
        "n_bins_total": int(k_pred.size),
        "n_bins_used": int(keep.sum()),
        "decades_below_peak": decades_below_peak,
        "worst_bin_k": float(k_pred[worst]),
        "worst_bin_log10_ratio": float(log_ratio[worst]),
        "worst_bin_ratio": float(10.0 ** log_ratio[worst]),
    }
