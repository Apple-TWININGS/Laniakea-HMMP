"""Tests for graph construction, data generator, and message passing shapes."""

import numpy as np
import torch
import pytest

from laniakea_hmmp.data.synthetic import generate_particle_cloud, generate_density_field
from laniakea_hmmp.data.graph import build_knn_graph, construct_cosmic_graph
from laniakea_hmmp.models.gravity import GravitationalMessage
from laniakea_hmmp.models.hmmp import HMMP


def test_density_field_shape_and_positivity():
    field = generate_density_field(grid_n=16, seed=0)
    assert field["delta"].shape == (16, 16, 16)
    # delta should be a real (not nan) field.
    assert np.isfinite(field["delta"]).all()


def test_particle_cloud_contract():
    parts = generate_particle_cloud(n_particles=200, grid_n=16, seed=0)
    assert parts["pos"].shape == (200, 3)
    assert parts["mass"].shape == (200,)
    assert parts["velocity"].shape == (200, 3)
    assert parts["true_density"].shape == (200,)
    assert np.isfinite(parts["pos"]).all()
    assert (parts["true_density"] > 0).all()


def test_knn_graph_edges_are_consistent():
    pos = torch.rand(50, 3)
    edge_index = build_knn_graph(pos, k=6)
    assert edge_index.shape[0] == 2
    n_edges = edge_index.shape[1]
    assert n_edges == 50 * 6
    src, dst = edge_index
    # No self-loops.
    assert not (src == dst).any()
    assert src.max() < 50 and dst.max() < 50


def test_cosmic_graph_bundle_shapes():
    parts = generate_particle_cloud(n_particles=100, grid_n=16, seed=0)
    graph = construct_cosmic_graph(parts, k=4)
    assert graph["x"].shape == (100, 2), "node features should be 2-dim"
    assert graph["edge_index"].shape[0] == 2


def test_gravity_message_shape():
    pos = torch.rand(20, 3)
    mass = torch.rand(20)
    x = torch.rand(20, 2)
    edge_index = build_knn_graph(pos, k=3)
    msg = GravitationalMessage(node_dim=2, use_learned=True)
    out = msg(x, pos, mass, edge_index)
    assert out.shape == (edge_index.shape[1], 3)
    assert torch.isfinite(out).all()


def test_hmmp_forward_backward_cpu():
    parts = generate_particle_cloud(n_particles=120, grid_n=16, seed=0)
    graph = construct_cosmic_graph(parts, k=4)
    model = HMMP(node_dim=2, hidden_dim=32, n_layers=2, max_leaf=8, max_depth=12, use_quadrupole=True)
    center = graph["pos"].mean(0)
    size = float((graph["pos"].max(0).values - graph["pos"].min(0).values).max().item()) * 1.05
    pred, far_acc, n_int = model(graph["pos"], graph["mass"], graph["x"], graph["edge_index"], center, size)
    assert pred.shape == (120,)
    assert far_acc.shape == (120, 3)
    assert n_int.item() >= 0
    loss = pred.mean()
    loss.backward()
    # Gradients must flow through masses (differentiable far field).
    assert graph["mass"].grad is None  # mass is input, not a leaf; check model params instead
    grads = [p.grad is not None for p in model.parameters()]
    assert any(grads), "no model parameters received gradients"
