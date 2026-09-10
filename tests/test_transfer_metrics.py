"""Tests for cross-simulator transfer metrics (src/laniakea_hmmp/evaluate/transfer.py).

These pin the calibration that makes the reported negative result readable: a
"normalised MSE" of 1.94 is near-zero correlation, not a success.
"""
from __future__ import annotations

import numpy as np
import pytest

from laniakea_hmmp.evaluate.transfer import REFERENCE_MSE, transfer_metrics, verdict_from_r


def _rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def _field_with_r(r: float, target: np.ndarray, seed: int = 0) -> np.ndarray:
    """Build a field whose Pearson correlation with `target` is ~r (exactly, up to noise)."""
    t = np.asarray(target, dtype=np.float64).ravel()
    n = t.size
    rng = _rng(seed)
    e = rng.normal(size=n)
    tz = (t - t.mean()) / t.std()
    e = e - e.dot(tz) / n * tz        # orthogonalise against the target
    e /= e.std()
    return r * tz + np.sqrt(max(0.0, 1.0 - r**2)) * e


def test_perfect_prediction_scores_zero() -> None:
    rng = _rng(1)
    t = rng.normal(size=50_000)
    m = transfer_metrics(t, t)
    assert m["normalised_mse"] == pytest.approx(0.0, abs=1e-9)
    assert m["pearson_r"] == pytest.approx(1.0, abs=1e-9)
    assert m["verdict"] == "strong transfer"


def test_zero_information_prediction_scores_one_and_is_flagged() -> None:
    """Outputting the mean gives MSE == 1 and must NOT be reported as valid identity."""
    rng = _rng(2)
    t = rng.normal(size=50_000)
    m = transfer_metrics(np.zeros_like(t), t)
    assert m["identity_valid"] is False
    assert m["normalised_mse"] is None
    assert m["verdict"].startswith("degenerate prediction")


def test_independent_fields_score_two() -> None:
    rng = _rng(3)
    n = 200_000
    m = transfer_metrics(rng.normal(size=n), rng.normal(size=n))
    assert m["normalised_mse"] == pytest.approx(REFERENCE_MSE["independent"], abs=0.05)
    assert abs(m["pearson_r"]) < 0.02


@pytest.mark.parametrize("r", [0.03, 0.3, 0.5])
def test_mse_r_identity_holds_for_non_degenerate_fields(r: float) -> None:
    """MSE == 2(1-r) must hold whenever both fields have real variance."""
    t = _rng(7).normal(size=200_000)
    m = transfer_metrics(_field_with_r(r, t, seed=11), t)
    assert m["identity_valid"] is True
    assert m["pearson_r"] == pytest.approx(r, abs=0.02)
    assert m["normalised_mse"] == pytest.approx(m["mse_from_r_identity"], abs=1e-9)
    assert m["normalised_mse"] == pytest.approx(2.0 * (1.0 - r), abs=0.06)


def test_reported_194_is_essentially_no_transfer() -> None:
    """Regression test: the paper's cross-simulator number implies r ~ 0.03, a failure."""
    r = 1.0 - 1.94 / 2.0
    assert r == pytest.approx(0.03, abs=1e-9)
    assert verdict_from_r(r).startswith("essentially no transfer")
    # A field at that correlation reproduces the reported normalised MSE.
    t = _rng(13).normal(size=400_000)
    m = transfer_metrics(_field_with_r(0.03, t, seed=17), t)
    assert m["pearson_r"] == pytest.approx(0.03, abs=0.01)
    assert m["normalised_mse"] == pytest.approx(1.94, abs=0.05)
    assert m["verdict"].startswith("essentially no transfer")


def test_shape_mismatch_raises() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        transfer_metrics(np.zeros(10), np.zeros(11))


def test_empty_input_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        transfer_metrics(np.zeros(0), np.zeros(0))
