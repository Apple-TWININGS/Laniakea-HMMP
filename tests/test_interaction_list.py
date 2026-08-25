"""Tests for the sparse Barnes-Hut interaction list used by the HMMP far field."""

import numpy as np
import torch
import pytest

from laniakea_hmmp.models.barnes_hut import BarnesHutTree


def _cloud(n: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    pos = torch.from_numpy(rng.uniform(0, 10, size=(n, 3))).float()
    mass = torch.from_numpy(rng.uniform(0.5, 2.0, size=n)).float()
    center = pos.mean(0)
    size = float((pos.max(0).values - pos.min(0).values).max().item()) * 1.2
    return pos, mass, center, size


def test_interaction_list_is_sparse():
    pos, mass, center, size = _cloud(n=2000)
    tree = BarnesHutTree(pos, center=center, size=size, max_leaf=8, max_depth=16)
    K = len(tree.cell_center)
    src, cell, _ns, _nc = tree.build_interaction_list(theta=0.5, device=torch.device("cpu"))
    n_int = src.numel()
    # The sparse list must be far smaller than the dense N*K matrix. For a random
    # cloud with theta=0.5 each node has ~O(branching*log N) interactions, not N.
    assert n_int < 0.25 * tree.n * K, f"interactions {n_int} vs dense {tree.n*K}"
    assert n_int <= 200 * tree.n, f"per-node interactions too high: {n_int/tree.n:.1f}"
    # Every interaction references a valid cell and a valid node.
    assert src.max() < tree.n and cell.max() < K
    assert src.min() >= 0 and cell.min() >= 0


def test_interaction_list_respects_opening_criterion():
    pos, mass, center, size = _cloud(n=800)
    tree = BarnesHutTree(pos, center=center, size=size, max_leaf=8, max_depth=16)
    src, cell, _ns, _nc = tree.build_interaction_list(theta=0.5, device=torch.device("cpu"))
    cell_center = torch.from_numpy(tree.cell_center).float()
    cell_size = torch.from_numpy(tree.cell_size).float()
    diff = pos[src] - cell_center[cell]
    dist = diff.norm(dim=-1)
    # All kept interactions must satisfy the opening criterion (size/dist < theta).
    ratio = cell_size[cell] / (dist + 1e-8)
    assert (ratio < 0.5).all(), "kept interactions must satisfy size/dist < theta"


def test_no_self_leaf_in_far_field():
    # A node's own leaf cell (tiny distance) must NOT appear in the far field.
    pos, mass, center, size = _cloud(n=400)
    tree = BarnesHutTree(pos, center=center, size=size, max_leaf=8, max_depth=16)
    src, cell, _ns, _nc = tree.build_interaction_list(theta=0.5, device=torch.device("cpu"))
    leaf_of = torch.from_numpy(tree.leaf_of).long()
    # No (node, its-own-leaf) pair should be in the list.
    self_pairs = (cell == leaf_of[src])
    assert not self_pairs.any(), "far field must exclude a node's own leaf cell"


def test_cache_reuses_tree():
    from laniakea_hmmp.models.hmmp import HMMP

    pos, mass, center, size = _cloud(n=500)
    x = torch.rand(500, 2)
    from laniakea_hmmp.data.graph import build_knn_graph

    edge_index = build_knn_graph(pos, k=4)
    model = HMMP(node_dim=2, hidden_dim=16, n_layers=2, max_leaf=8, max_depth=12)
    out1 = model(pos, mass, x, edge_index, center, size)
    tree1 = model._tree
    # Calling again with the *same* tensor should reuse the cached tree.
    out2 = model(pos, mass, x, edge_index, center, size)
    assert model._tree is tree1, "tree should be cached and reused for identical positions"
