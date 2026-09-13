"""Self-certification: iterate an approximate operator on itself to obtain an error bar.

Motivation
----------
An approximate N-body operator can be checked two ways today, and neither is usable at scale:

  * against a brute-force sum -- exact, but O(Q N), so at 2.3M particles one can afford a
    sample of query nodes and not the field;
  * against an analytic bound -- safe at any N, but loose (11-48x on controlled cells, see
    paper Appendix ``app:secondorder``), so it certifies without predicting.

The operator offers a third route that needs no reference and no bound. Evaluate it at two
*levels* of its own accuracy knob and subtract. The difference is the hierarchical surplus, and
it is not an upper bound on the omitted term -- to leading order it IS the omitted term. So the
surplus is simultaneously an error estimate and a correction:

    s_i        = f_{i+1} - f_i                     surplus between consecutive levels
    rho        = <s_{i+1}, s_i> / <s_i, s_i>       signed, projected ratio of surpluses
    err(f_i)  ~= s_i / (rho - 1)                   error bar on level i
    f_rich     = f_i + s_i / (1 - rho)             Richardson extrapolant

The ratio must be SIGNED and projected on the surplus. A ratio of magnitudes cannot distinguish
a converging series (rho > 0) from an alternating one (rho < 0); using the magnitude turns the
extrapolation into an anti-correction. (That mistake was made and measured: the reported gain
came out below 1, median 0.76x, purely from the sign.)

Two families of level are available. \textbf{Both were measured at operator level and BOTH FAIL.}

  * ORDER refinement -- the same interaction list at multipole orders 0, 2, 4, ... This needed an
    order-general far field, which now exists and is verified
    (``models/multipole_any_order.py``; see its STATUS block for the cross-checks, and
    ``scripts/_diag_any_order.py`` for how a 5.0x multiplicity bug in it was isolated).
    On the real tree with the list held fixed it still fails: per-node
    ``|err|/|surplus|`` has median 0.27/0.15 with ranges spanning 8-10 decades, per-node
    ``-cos(err, surplus)`` is only -0.12/-0.25, and the reported bar UNDERSTATES the true error,
    worst case 3.5e7.
  * ANGLE refinement -- the same operator at theta, theta/2, theta/4, ... Needs NO new code. The
    interaction list changes between levels, so the surplus mixes truncation error with the list
    change; it fails too, understating by 1.57x-9.42x.

WHY BOTH FAIL, and why that is the paper's argument. The surplus is essentially exact for ONE
isolated cell (``scripts/selfcertify_surplus.py``: size ratio median 1.008, alignment 0.998) but the
assembled far-field error is a sum over many admitted cells with different convergence ratios and
largely uncorrelated error directions. One surplus vector cannot represent that mixture, and an
unlucky borderline cell produces a large true error the surplus does not flag. A bar that
understates is worse than no bar, because it certifies what it should have caught. This is
"a mean is not a bound" one level up: an error ESTIMATOR is not a bound either. The paper therefore
rests on the provable per-interaction bound plus an external reference, not on this iterator; the
iterator is kept as the reproducible negative result.

The class below is the mechanism, and it is correct for what it does -- it is the aggregation of a
mixture that fails, not the arithmetic:

Both reduce to the same iterator over a sequence of callables, which is what this module is.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import torch

__all__ = ["SurplusResult", "SurplusIterator", "signed_surplus_ratio"]


def signed_surplus_ratio(s_prev: torch.Tensor, s: torch.Tensor) -> float:
    """Signed ratio rho = <s_prev, s> / <s, s>, i.e. the surplus ratio projected on the latest.

    Projecting rather than dividing norms is what makes the sign available. For a tensor-valued
    field the two agree only when the successive surpluses are collinear, which they are not at
    small cell-separation ratios; the projection is the component that actually matters for the
    geometric-series correction.
    """
    denom = float((s * s).sum())
    if denom <= 0.0:
        return 0.0
    return float((s_prev * s).sum()) / denom


@dataclass
class SurplusResult:
    """Everything the iterator knows, per level and per query node."""

    levels: list[str] = field(default_factory=list)
    values: list[torch.Tensor] = field(default_factory=list)
    surpluses: list[torch.Tensor] = field(default_factory=list)
    rho: list[float] = field(default_factory=list)
    error_bar: torch.Tensor | None = None
    estimate: torch.Tensor | None = None
    stopped_at: int = -1
    meta: dict[str, Any] = field(default_factory=dict)


class SurplusIterator:
    """Iterate a sequence of accuracy levels of one operator and certify the result.

    Parameters
    ----------
    levels
        Callables, ordered **least accurate first**, each returning the field at the query nodes
        as a tensor with the query axis first. They are evaluated lazily and at most once each.
    tolerance
        Optional stopping threshold on the *relative* error bar
        ``||error_bar|| / ||value||`` at the finest level reached. When it is met the iterator
        stops and does not evaluate further levels.
    min_levels
        Never stop before this many levels have been evaluated (default 3, the minimum for a
        ratio). With ``tolerance`` set this guards against stopping on a ratio fitted from a
        single surplus.

    Notes
    -----
    The error bar attached to level ``i`` uses the *next* level, so the finest level evaluated
    has no bar of its own; ``SurplusResult.error_bar`` is therefore the bar on the
    second-finest level scaled onto the finest by the same ratio, and
    ``SurplusResult.estimate`` is the extrapolant, which is what should be quoted.
    """

    def __init__(self, levels: Sequence[Callable[[], torch.Tensor]],
                 names: Sequence[str] | None = None,
                 tolerance: float | None = None, min_levels: int = 3) -> None:
        if len(levels) < 2:
            raise ValueError("need at least two levels to form a surplus")
        self._levels = list(levels)
        self._names = list(names) if names is not None else [f"L{i}" for i in range(len(levels))]
        if len(self._names) != len(self._levels):
            raise ValueError("names and levels must have equal length")
        self.tolerance = tolerance
        self.min_levels = max(2, int(min_levels))

    def run(self, reference: torch.Tensor | None = None) -> SurplusResult:
        res = SurplusResult()
        prev_s: torch.Tensor | None = None
        for i, fn in enumerate(self._levels):
            val = fn()
            res.levels.append(self._names[i])
            res.values.append(val)
            if i > 0:
                s = res.values[i] - res.values[i - 1]
                res.surpluses.append(s)
                if prev_s is not None:
                    res.rho.append(signed_surplus_ratio(prev_s, s))
                prev_s = s
            if (self.tolerance is not None and i + 1 >= self.min_levels
                    and len(res.rho) >= 1):
                bar = self._bar(res)
                nrm = float(val.flatten().norm())
                if nrm > 0 and bar / nrm < self.tolerance:
                    res.stopped_at = i
                    break
        if len(res.surpluses) == 0:
            raise RuntimeError("iterator produced no surplus; need two distinct levels")
        res.estimate = self._extrapolant(res)
        res.error_bar = self._bar(res)
        if reference is not None:
            res.meta["err_finest"] = float(
                (res.values[-1] - reference).flatten().norm())
            res.meta["err_extrap"] = float(
                (res.estimate - reference).flatten().norm())
            bar = float(res.error_bar.flatten().norm())
            res.meta["bar"] = bar
            if bar > 0:
                res.meta["bar_calibration"] = res.meta["err_extrap"] / bar
        return res

    # -- helpers -----------------------------------------------------------------
    @staticmethod
    def _rho_last(res: SurplusResult) -> float:
        """The ratio to use for the final extrapolation.

        With three or more levels this is the projected ratio of the last two surpluses. With
        exactly two it cannot be measured, and the extrapolant collapses to the finer level
        (rho = 0), which is the honest answer: a single surplus gives a size for the error but
        no correction factor.
        """
        return res.rho[-1] if res.rho else 0.0

    def _extrapolant(self, res: SurplusResult) -> torch.Tensor:
        rho = self._rho_last(res)
        finest = res.values[-1]
        if abs(rho) >= 1.0 or not res.rho:
            return finest
        # geometric model err_{i+1} = rho err_i  =>  err_i = s/(rho-1)  =>  f = f_i + s/(1-rho)
        return res.values[-2] + res.surpluses[-1] / (1.0 - rho)

    def _bar(self, res: SurplusResult) -> torch.Tensor:
        """Per-node |error| estimate at the finest level reached.

        The last surplus bounds the error of the second-finest level; scaling by the same ratio
        carries it onto the finest, which is what a caller quoting the finest level needs.
        """
        rho = self._rho_last(res)
        s = res.surpluses[-1]
        if not res.rho:
            return s
        return (s * abs(rho) / abs(1.0 - rho)) if abs(1.0 - rho) > 0 else s
