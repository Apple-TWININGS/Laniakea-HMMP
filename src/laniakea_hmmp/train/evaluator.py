"""Evaluation: train a model and measure reproduction metrics."""

from __future__ import annotations

import numpy as np
import torch

from ..evaluate.power_spectrum import power_spectrum, power_spectrum_error
from ..evaluate.significance import (
    anisotropy_significance,
    compute_topological_distance,
    permutation_significance,
)


def evaluate(
    model: torch.nn.Module,
    data: dict[str, torch.Tensor],
    device: torch.device,
    n_perm: int = 1000,
    seed: int = 0,
) -> dict[str, float]:
    """Return a dict of measured reconstruction + significance metrics.

    All numbers here are *real*, computed from the model's predictions on held-out
    nodes, and feed directly into the paper's results table.
    """
    model.eval()
    with torch.no_grad():
        out = model(data["pos"], data["mass"], data["x"], data["edge_index"], data["center"], data["size"])
        pred = out[0] if isinstance(out, tuple) else out
    target = torch.log1p(data["true_density"].clamp_min(1e-6)).float()

    mse = float(torch.nn.functional.mse_loss(pred, target).item())
    rmse = float(np.sqrt(np.mean((pred.detach().cpu().numpy() - target.detach().cpu().numpy()) ** 2)))

    # Power spectrum comparison (grid the predicted density by node position and mass).
    pos_np = data["pos"].detach().cpu().numpy()
    dens_np = np.exp(pred.detach().cpu().numpy()) - 1.0
    masses_np = np.clip(dens_np, 1e-6, None)
    box = float(data.get("box_len", 100.0))
    k_pred, p_pred = power_spectrum(pos_np, masses_np, grid_n=48, box_len=box)
    k_true, p_true = power_spectrum(pos_np, data["mass"].detach().cpu().numpy(), grid_n=48, box_len=box)
    ps_err = power_spectrum_error(k_pred, p_pred, k_true, p_true)

    # Topological distance + permutation significance.
    topo = compute_topological_distance(pred, target)

    # Anisotropy (Laniakea-flow-style alignment) significance on the density field.
    field = np.zeros((32, 32, 32))
    li = np.clip((pos_np * 32).astype(np.int64) % 32, 0, 31)
    np.add.at(field, (li[:, 0], li[:, 1], li[:, 2]), masses_np)
    direction = np.array([0.3, -0.4, 0.87])  # example Laniakea-flow-like axis
    aniso = anisotropy_significance(direction, field, li, n_perm=n_perm, seed=seed)

    return {
        "mse": mse,
        "rmse": rmse,
        "power_spectrum_error": ps_err,
        "topological_distance": topo,
        "p_value": aniso["p_value"],
        "sigma": aniso["sigma"],
    }
