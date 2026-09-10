"""Transfer metrics for cross-simulator / cross-box evaluation.

The scalar "normalised MSE" that is common in domain-adaptation reporting is easy to
misread, so this module never reports it alone. For two fields z-scored to zero mean and
unit variance the following calibration holds:

    perfect predictor            MSE = 0
    predictor outputs the mean   MSE = 1
    uncorrelated unit-variance   MSE = 2

and, provided both fields have non-degenerate variance,

    MSE = 2 * (1 - r)      <=>      r = 1 - MSE / 2

A "normalised MSE" of 1.94 is therefore *not* good: it sits between "predicts the mean"
(1.0) and "uncorrelated" (2.0) and implies r ~ 0.03.

The identity fails when the prediction collapses to a constant (near-zero variance),
because z-scoring then divides by ~0 and the MSE becomes exactly 1 regardless of the
target. `transfer_metrics` detects that case and withholds the identity.
"""
from __future__ import annotations

import numpy as np

__all__ = ["transfer_metrics", "verdict_from_r"]

#: Calibration references for z-scored fields.
REFERENCE_MSE = {"perfect": 0.0, "zero_information": 1.0, "independent": 2.0}

_VARIANCE_FLOOR = 1e-8


def verdict_from_r(r: float) -> str:
    """Map a correlation coefficient to a plain-language transfer verdict."""
    if r > 0.7:
        return "strong transfer"
    if r > 0.3:
        return "weak-to-moderate transfer"
    if r > 0.1:
        return "very weak transfer"
    return "essentially no transfer (report as negative result)"


def transfer_metrics(pred, target) -> dict:
    """Compute transfer metrics between a prediction and a target field.

    Both inputs are flattened; pass scalar density/overdensity fields (not vector fields
    whose components have different meanings).

    Returns a dict with the normalised MSE, the directly measured Pearson r (never
    inferred from the MSE), the identity check, the raw standard deviations, and a
    machine-readable verdict.
    """
    p = np.asarray(pred, dtype=np.float64).ravel()
    t = np.asarray(target, dtype=np.float64).ravel()
    if p.shape != t.shape:
        raise ValueError(f"shape mismatch: pred {p.shape} vs target {t.shape}")
    if p.size == 0:
        raise ValueError("empty input")

    pred_std = float(p.std())
    target_std = float(t.std())
    variance_ratio = pred_std / max(target_std, _VARIANCE_FLOOR)

    # The variance-based identity requires both fields to have real spread.
    identity_valid = bool(pred_std > _VARIANCE_FLOOR and target_std > _VARIANCE_FLOOR)

    if not identity_valid:
        return {
            "n": int(p.size),
            "normalised_mse": None,
            "pearson_r": None,
            "r_squared": None,
            "mse_from_r_identity": None,
            "identity_valid": False,
            "pred_std_raw": pred_std,
            "target_std_raw": target_std,
            "variance_ratio_pred_over_target": variance_ratio,
            "verdict": "degenerate prediction (near-zero variance); metrics not interpretable",
            "reference_mse": dict(REFERENCE_MSE),
        }

    pz = (p - p.mean()) / p.std()
    tz = (t - t.mean()) / t.std()
    normalised_mse = float(np.mean((pz - tz) ** 2))
    # Pearson r is affine-invariant, so this equals the correlation of the raw fields.
    pearson_r = float(np.mean(pz * tz))

    return {
        "n": int(p.size),
        "normalised_mse": normalised_mse,
        "pearson_r": pearson_r,
        "r_squared": pearson_r**2,
        "mse_from_r_identity": 2.0 * (1.0 - pearson_r),
        "identity_valid": True,
        "pred_std_raw": pred_std,
        "target_std_raw": target_std,
        "variance_ratio_pred_over_target": variance_ratio,
        "verdict": verdict_from_r(pearson_r),
        "reference_mse": dict(REFERENCE_MSE),
    }
