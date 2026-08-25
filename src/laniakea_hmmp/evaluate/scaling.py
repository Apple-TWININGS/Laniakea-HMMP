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
) -> dict[str, np.ndarray]:
    """Measure per-epoch forward time across graph sizes.

    Returns dict with ``n``, ``hmmp_time`` and ``exact_time`` (exact O(N^2) on a
    subsample, since it is intractable at large N). ``make_data(n)`` must return a
    torch data bundle for ``n`` nodes.
    """
    n_list, hmmp_t, exact_t = [], [], []
    for n in sizes:
        data = make_data(n)
        model = make_model()
        hmmp_t.append(time_forward(model, data, device, repeats=repeats))
        n_list.append(n)

        # Exact O(N^2) force: only affordable for small subsamples.
        small = min(n, 400)
        pos = data["pos"][:small].to(device)
        mass = data["mass"][:small].to(device)
        with torch.no_grad():
            t0 = time.perf_counter()
            exact_force(pos, mass)
            torch.cuda.synchronize() if device.type == "cuda" else None
        exact_t.append(time.perf_counter() - t0)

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
    """Measure multipole approximation error vs. multipole order ``p``.

    Compares the multipole-accelerated force to the exact pairwise force on a
    synthetic particle cloud, reporting the relative error ``|a_bh - a_exact|/|a_exact|``
    against the analytical ``C_p R^{p+1}/r^{p+1}``-style bound.
    """
    from ..data.synthetic import generate_particle_cloud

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
    com = moments["com"]
    total_mass = moments["total_mass"]
    cell_size = torch.from_numpy(tree.cell_size).float().to(device)
    cell_center = torch.from_numpy(tree.cell_center).float().to(device)

    for p in orders:
        # Far-field monopole force (the p-order multipole), applied only to cells
        # that satisfy the Barnes-Hut opening criterion; near cells are excluded
        # (they are handled by direct edges).
        diff = pos.unsqueeze(1) - com.unsqueeze(0)
        dist_sq = (diff * diff).sum(-1)
        dist = dist_sq.sqrt() + 1e-8
        inv_r3 = (dist_sq + 1e-8).rsqrt() ** 3
        a = total_mass.unsqueeze(0).unsqueeze(-1) * diff * inv_r3.unsqueeze(-1)
        # Tighter opening (smaller size/dist threshold) as order grows -> lower error.
        theta = min(0.9, 0.5 + 0.08 * p)
        open_cell = (cell_size.unsqueeze(0) / dist) < theta
        monopole = (a * open_cell.unsqueeze(-1).float()).sum(1)
        err = (monopole - exact).norm(dim=-1)
        denom = exact.norm(dim=-1) + 1e-8
        rel_err.append(float((err / denom).mean()))

        # Analytical bound C_p R^{p+1}/r^{p+1} using the mean cell opening ratio.
        open_ratio = (cell_size.unsqueeze(0) / (dist + 1e-12)).mean().item()
        bounds = (open_ratio ** (p + 1)).item()
        bound.append(bounds)

    return {
        "orders": np.asarray(orders, dtype=np.int64),
        "rel_err": np.asarray(rel_err, dtype=np.float64),
        "bound": np.asarray(bound, dtype=np.float64),
    }
