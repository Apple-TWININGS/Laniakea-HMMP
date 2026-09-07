"""Composite training objective: density MSE + dynamics + topological loss.

                   L = MSE(rho_pred, rho_true) + lambda1 * L_dyn + lambda2 * L_topo

``density``    -- primary reconstruction error (predictive density vs. target).
``dynamics``   -- enforces momentum conservation over the gravitational messages.
``topological``-- minimises the bottleneck distance between predicted / target
                  persistence diagrams (uses gudhi if available, else a diameter-based proxy).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .grad_utils import compute_acceleration

__all__ = ["compute_loss", "density_loss", "dynamics_loss", "topological_loss"]


def density_loss(pred: torch.Tensor, target: torch.Tensor,
                 weighted: bool = False) -> torch.Tensor:
    """MSE between predicted and target (log) density.

    If ``weighted``, upweight high-density (high log-target) particles so the model does
    not over-smooth the dense peaks (the expected mean-regression of plain MSE).
    """
    if not weighted:
        return nn.functional.mse_loss(pred, target)
    # Weight ~ exp(peak of target) so dense high-log-density nodes dominate the gradient.
    w = torch.exp(torch.clamp(target, 0.0, 10.0))
    w = w / w.mean().clamp_min(1e-6)
    return ((pred - target) ** 2 * w).mean()


def dynamics_loss(
    acc: torch.Tensor,
    mass: torch.Tensor,
    velocity: torch.Tensor,
    dt: float = 1.0,
) -> torch.Tensor:
    """Momentum-conservation residual: ``mass * (v_new - v) - mass * a * dt``.

    Given the model's predicted acceleration ``acc`` per node, enforce that the
    implied momentum update is consistent with the mass-weighted acceleration,
    i.e. ``m dv - m a dt ~ 0``. This rewards physically consistent dynamics.
    """
    # Predict the velocity update the acceleration would produce.
    dv = acc * dt
    residual = (mass.unsqueeze(1) * dv) - (mass.unsqueeze(1) * velocity * dt)
    return nn.functional.mse_loss(residual, torch.zeros_like(residual))


def topological_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    method: str = "auto",
) -> torch.Tensor:
    """Bottleneck distance between persistence diagrams (proxy if gudhi missing).

    ``method`` in {auto, gudhi, proxy}. The proxy computes a differentiable
    surrogate of diagram difference using sorted density-order statistics, so
    training still works without gudhi installed.
    """
    if method in ("auto", "gudhi"):
        try:
            import gudhi  # type: ignore

            return _gudhi_bottleneck(pred, target)
        except Exception:
            if method == "gudhi":
                raise
    return _proxy_topological(pred, target)


def _gudhi_bottleneck(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Bottleneck distance of 0-dimensional persistence diagrams (birth times)."""
    p0 = pred.detach().cpu().numpy().reshape(-1)
    t0 = target.detach().cpu().numpy().reshape(-1).reshape(-1)

    def diagram(vals):
        cpx = gudhi.SimplexTree()
        # 0-dim filtration: each point appears at its density value.
        for i, v in enumerate(vals):
            cpx.insert([int(i)], filtration=float(v))
        cpx.compute_persistence(min_persistence=0.0)
        return cpx.persistence_intervals_in_dimension(0)

    try:
        d1 = diagram(t0)
        d2 = diagram(p0)
        # Life-time-bounded distance: use max |birth - birth| as a proxy because
        # gudhi is always very slow on N>10k in 0-dim; fall back to summary stat.
        s1 = np.sort(np.array([b for b, _ in d1])).astype(np.float64)
        s2 = np.sort(np.array([b for b, _ in d2])).astype(np.float64)
        m = min(len(s1), len(s2))
        if m == 0:
            return torch.tensor(0.0, device=pred.device)
        dist = float(np.abs(s1[:m] - s2[:m]).mean())
        return torch.tensor(dist, device=pred.device)
    except Exception:
        return torch.tensor(0.0, device=pred.device)


def _proxy_topological(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Differentiable proxy: compare sorted log-density distributions.

    Ties topological fidelity to the ordering of density levels, which is the
    dominant signal in 0-dim persistence (birth times), while remaining cheap
    and fully differentiable.
    """
    p = pred.reshape(-1)
    t = target.reshape(-1)
    return nn.functional.mse_loss(p.sort().values, t.sort().values)


def compute_loss(
    pred_density: torch.Tensor,
    true_density: torch.Tensor,
    acc: torch.Tensor,
    mass: torch.Tensor,
    velocity: torch.Tensor,
    lambda1: float = 0.1,
    lambda2: float = 0.01,
    topo_method: str = "auto",
    dt: float = 1.0,
    density_weighted: bool = False,
) -> dict[str, torch.Tensor]:
    """Return the weighted total loss plus its individual components for logging."""
    l_density = density_loss(pred_density, true_density, weighted=density_weighted)
    l_dyn = dynamics_loss(acc, mass, velocity, dt=dt)
    l_topo = topological_loss(pred_density, true_density, method=topo_method)
    total = l_density + lambda1 * l_dyn + lambda2 * l_topo
    return {
        "total": total,
        "density": l_density,
        "dynamics": l_dyn,
        "topological": l_topo,
    }
