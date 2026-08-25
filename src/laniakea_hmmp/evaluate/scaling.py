"""Scaling behaviour: empirical runtime and error-vs-order analysis.

This module produces the data behind the paper's two core quantitative arguments:
  * ``O(N log N)`` scaling of HMMP (vs. ``O(N^2)`` exact message passing), and
  * the theory-vs-empirical error curve as a function of multipole order ``p``.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from ..models.barnes_hut import BarnesHutTree, exact_force

__all__ = ["measure_scaling", "measure_error_vs_order", "time_forward"]


def time_forward(model, data: dict[str, torch.Tensor], device: torch.device, repeats: int = 3) -> float:
    """Wall-clock seconds per forward pass, averaged over ``repeats``."""
    model = model.to(device)
    model.eval()
    pos = data["pos"].to(device)
    mass = data["mass"].to(device)
    x = data["x"].to(device)
    edge_index = data["edge_index"].to(device)
    center = pos.mean(0).detach()
    size = float((pos.max(0).values - pos.min(0).values).max().item()) * 1.05

    with torch.no_grad():
        for _ in range(2):  # warmup
            model(pos, mass, x, edge_index, center, size)
        t0 = time.perf_counter()
        for _ in range(repeats):
            model(pos, mass, x, edge_index, center, size)
        torch.cuda.synchronize() if device.type == "cuda" else None
    return (time.perf_counter() - t0) / repeats


def measure_scaling(
    sizes: list[int],
    make_model,
    make_data,
    device: torch.device,
    repeats: int = 3,
    exact_cap: int = 5000,
) -> dict[str, np.ndarray]:
    """Measure forward time across graph sizes for HMMP (O(N log N)) vs exact O(N^2).

    HMMP time is measured at full ``N``; the exact pairwise force is measured only
    while ``N <= exact_cap`` (it is intractable beyond that) and marked NaN
    otherwise, making the O(N^2) vs O(N log N) divergence visible.
    """
    n_list, hmmp_t, exact_t = [], [], []
    for n in sizes:
        data = make_data(n)
        model = make_model()
        hmmp_t.append(time_forward(model, data, device, repeats=repeats))
        n_list.append(n)

        if n <= exact_cap:
            pos = data["pos"].to(device)
            mass = data["mass"].float().to(device)
            with torch.no_grad():
                t0 = time.perf_counter()
                exact_force(pos, mass)
                torch.cuda.synchronize() if device.type == "cuda" else None
            exact_t.append(time.perf_counter() - t0)
        else:
            exact_t.append(float("nan"))

    return {
        "n": np.asarray(n_list, dtype=np.int64),
        "hmmp_time": np.asarray(hmmp_t, dtype=np.float64),
        "exact_time": np.asarray(exact_t, dtype=np.float64),
    }


def measure_error_vs_order(
    n_points: int = 1000,
    grid_n: int = 32,
    seed: int = 0,
    orders: list[int] | None = None,
    device: torch.device | None = None,
) -> dict[str, np.ndarray]:
    """Measure the FULL Barnes-Hut (near-leaf + far) error vs. the opening parameter.

    ``order`` maps to a tighter opening threshold ``theta`` (smaller theta = more
    accurate = higher effective multipole order) and we report the relative error of
    the complete BH force (near-leaf direct sums + far-field multipole) against the
    exact pairwise force. Error should *decrease* as ``theta`` shrinks, which is the
    meaningful "theory vs empirical" curve for Figure 1(left).
    """
    from ..data.synthetic import generate_particle_cloud
    from ..models.hmmp import HMMP

    device = device or torch.device("cpu")
    particles = generate_particle_cloud(n_particles=n_points, grid_n=grid_n, seed=seed)
    pos = torch.from_numpy(particles["pos"]).float().to(device)
    mass = torch.from_numpy(particles["mass"]).float().to(device)
    center = pos.mean(0).detach()
    size = float((pos.max(0).values - pos.min(0).values).max().item()) * 1.05

    tree = BarnesHutTree(pos, center=center, size=size, max_leaf=8, max_depth=20)
    moments = tree.moments(mass)
    exact = exact_force(pos, mass)

    orders = orders or [1, 2, 3, 4, 5, 6]
    rel_err, bound = [], []
    # A larger "order" p -> a tighter opening criterion theta (more cells resolved).
    model = HMMP(node_dim=2, hidden_dim=8, n_layers=1, max_leaf=8, max_depth=20, use_quadrupole=False)
    layer = model.layers[0]
    cell_size = torch.from_numpy(tree.cell_size).float().to(device)
    # Mean geometric opening ratio used for the analytical bound.
    diff = pos.unsqueeze(1) - torch.from_numpy(tree.cell_center).float().to(device).unsqueeze(0)
    open_ratio = (cell_size.unsqueeze(0) / (diff.norm(dim=-1) + 1e-12)).mean().item()

    for p in orders:
        theta = max(0.05, 0.7 / (1.0 + 0.5 * p))  # monotone: bigger p -> smaller theta
        ll = tree.build_interaction_list(theta=theta, device=device)
        with torch.no_grad():
            far = layer.far_field_acceleration(tree, moments, pos, mass, theta=theta, interaction_list=ll)
            leaf = layer.near_leaf_acceleration(tree, pos, mass, theta=theta, interaction_list=ll)
        total = leaf + far
        err = (total - exact).norm(dim=-1)
        denom = exact.norm(dim=-1) + 1e-8
        rel_err.append(float((err / denom).mean()))
        # Analytical bound C_p R^{p+1}/r^{p+1}.
        bound.append(open_ratio ** (p + 1))

    return {
        "orders": np.asarray(orders, dtype=np.int64),
        "rel_err": np.asarray(rel_err, dtype=np.float64),
        "bound": np.asarray(bound, dtype=np.float64),
    }
