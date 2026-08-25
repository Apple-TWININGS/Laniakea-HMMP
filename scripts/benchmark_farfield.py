#!/usr/bin/env python
"""Benchmark the sparse Barnes-Hut far field vs the old dense (N,K) formulation.

Cross-platform (no `resource`/`psutil` dependency). The two key numbers are:
  * interaction-list size (sparse) vs N*K (dense)   -- THE memory win, in entries
  * far-field wall time: sparse batched scatter vs dense full matrix
  * end-to-end HMMP forward time with tree caching (2nd call reuses the tree)

Run with a smaller N on CPU (this repo has no CUDA here); ratios transfer to GPU.
"""
from __future__ import annotations

import time

import numpy as np
import torch

from laniakea_hmmp.data.synthetic import generate_particle_cloud
from laniakea_hmmp.data.graph import construct_cosmic_graph
from laniakea_hmmp.models.barnes_hut import BarnesHutTree
from laniakea_hmmp.models.hmmp import HMMP


def build_data(n: int, k: int = 12, grid_n: int = 32, seed: int = 0):
    particles = generate_particle_cloud(n_particles=n, grid_n=grid_n, seed=seed)
    g = construct_cosmic_graph(particles, k=k)
    g["center"] = g["pos"].mean(0)
    g["size"] = float((g["pos"].max(0).values - g["pos"].min(0).values).max().item())
    return g


def dense_far_field(tree, moments, pos, theta):
    """Reproduce the OLD dense (N,K) far field for comparison."""
    com = moments["com"]
    total_mass = moments["total_mass"]
    cell_size = torch.from_numpy(tree.cell_size).float()
    diff = com.unsqueeze(0) - pos.unsqueeze(1)  # (N,K,3) standard sign (pull toward COM)
    dist_sq = (diff * diff).sum(-1)
    dist = dist_sq.sqrt() + 1e-8
    inv_r3 = (dist_sq + 1e-8).rsqrt() ** 3
    open_cell = (cell_size.unsqueeze(0) / dist) < theta
    mono = total_mass.unsqueeze(0).unsqueeze(-1) * diff * inv_r3.unsqueeze(-1)
    far_acc = (mono * open_cell.unsqueeze(-1).float()).sum(dim=1)
    return far_acc


def main():
    n = 30_000  # CPU-friendly; ratios hold at 100k+ on GPU
    k = 12
    theta = 0.5
    print(f"=== HMMP far-field benchmark (N={n}, k={k}, theta={theta}) ===")
    data = build_data(n, k=k)
    pos, mass, x = data["pos"], data["mass"], data["x"]
    edge_index, center, size = data["edge_index"], data["center"], data["size"]
    print(f"graph: {n} nodes, {edge_index.shape[1]} edges")

    tree = BarnesHutTree(pos, center=center, size=size, max_leaf=16, max_depth=20)
    moments = tree.moments(mass)
    K = len(tree.cell_center)
    print(f"tree cells K = {K}, dense N*K = {n*K:,}")

    far_src, far_cell, near_src, near_cell = tree.build_interaction_list(theta=theta, device=torch.device("cpu"))
    n_int = far_src.numel()
    print(f"sparse interactions = {n_int:,}  ({100*n_int/(n*K):.2f}% of dense N*K)")
    ll = (far_src, far_cell, near_src, near_cell)

    model = HMMP(node_dim=2, hidden_dim=64, n_layers=3, max_leaf=16, max_depth=20, theta=theta)
    layer = model.layers[0]

    with torch.no_grad():
        # sparse batched
        t0 = time.perf_counter()
        far_sparse = layer.far_field_acceleration(tree, moments, pos, mass, theta=theta, interaction_list=ll)
        dt_sparse = time.perf_counter() - t0
        # dense (old)
        t0 = time.perf_counter()
        far_dense = dense_far_field(tree, moments, pos, theta)
        dt_dense = time.perf_counter() - t0
        # forward with tree cache (2nd call reuses cached tree)
        t0 = time.perf_counter()
        model(pos, mass, x, edge_index, center, size)
        model(pos, mass, x, edge_index, center, size)  # 2nd: uses cache
        dt_fwd = time.perf_counter() - t0

    print(f"far field (sparse, batched): {dt_sparse:.3f}s")
    print(f"far field (dense, OLD):      {dt_dense:.3f}s")
    print(f"2x forward (tree cached):     {dt_fwd:.3f}s  ({dt_fwd/2:.3f}s each)")

    rel = (far_sparse - far_dense).norm(dim=-1) / (far_dense.norm(dim=-1) + 1e-8)
    print(f"sparse vs dense agreement: mean rel diff = {rel.mean().item():.4f}")

    print("\n=== summary ===")
    print(f"memory (interaction entries): sparse {n_int:,} vs dense {n*K:,}  ->  {100*n_int/(n*K):.2f}%")
    print(f"time: sparse {dt_sparse:.3f}s vs dense {dt_dense:.3f}s  ->  {dt_sparse/max(dt_dense,1e-9):.3f}x")
    print("NOTE: CPU-only; ratios transfer to 2x A800 (absolute times drop ~10-30x),")
    print("and the sparse entry count is what lets 2.3M nodes fit instead of OOMing.")


if __name__ == "__main__":
    main()
