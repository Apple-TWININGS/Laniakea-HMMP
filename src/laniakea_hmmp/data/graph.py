"""Graph construction from particle positions.

Builds a kNN or radius graph over 3D particle positions. A ``scipy.spatial.cKDTree``
path is the default (works on CPU and is deterministic); torch-geometric's
``radius_graph`` / ``knn_graph`` are used when available for GPU acceleration.

The returned edge index follows the ``(2, E)`` COO convention used by both
PyTorch Geometric and this package's own scatter-based message passing.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree

__all__ = ["build_knn_graph", "build_radius_graph", "construct_cosmic_graph"]


def _to_edge_index(src: np.ndarray, dst: np.ndarray) -> torch.Tensor:
    """Stack source/target node arrays into a (2, E) COO edge index."""
    edges = np.concatenate([src[None, :], dst[None, :]], axis=0)
    return torch.from_numpy(edges.astype(np.int64))


def build_knn_graph(
    pos: torch.Tensor,
    k: int = 8,
    batch: torch.Tensor | None = None,
    use_torch_geometric: bool = False,
    query_batch: int | None = None,
) -> torch.Tensor:
    """Return a (2, E) directed kNN edge index.

    For a single graph (``batch is None``), ``pos`` is ``(N, 3)``. When ``batch``
    is supplied, ``pos`` is a concatenated (``sum(N_b), 3``) tensor and edges are
    computed within each graph only.

    ``query_batch`` limits how many points are queried at once from the cKDTree,
    keeping peak memory bounded for very large N (e.g. millions of nodes).
    """
    if use_torch_geometric:
        try:
            from torch_geometric.nn import knn_graph  # type: ignore

            return knn_graph(pos, k=k, batch=batch, loop=False)
        except Exception as exc:  # pragma: no cover - graceful fallback
            print(f"[graph] torch-geometric knn_graph unavailable, using cKDTree ({exc})")

    pos_np = pos.detach().cpu().numpy()

    if batch is None:
        tree = cKDTree(pos_np)
        if query_batch is None or len(pos_np) <= query_batch:
            _, idx = tree.query(pos_np, k=k + 1)
            src = np.repeat(np.arange(len(pos_np)), k)
            nbr = idx[:, 1 : k + 1]
            dst = nbr.reshape(-1)
            return _to_edge_index(src, dst)
        # Batched queries: keep only the k nearest indices at a time.
        src_list, dst_list = [], []
        n = len(pos_np)
        for s in range(0, n, query_batch):
            e = min(s + query_batch, n)
            _, idx = tree.query(pos_np[s:e], k=k + 1)
            nbr = idx[:, 1 : k + 1]
            gsrc = np.repeat(np.arange(s, e), k)
            gdst = nbr.reshape(-1)
            src_list.append(gsrc)
            dst_list.append(gdst)
        return _to_edge_index(np.concatenate(src_list), np.concatenate(dst_list))

    # Batched: build per-graph, offset node indices.
    batch_np = batch.detach().cpu().numpy()
    uniq, starts = np.unique(batch_np, return_index=True)
    offsets = np.concatenate([[0], np.cumsum(np.bincount(batch_np))])
    src_list, dst_list = [], []
    for g, _start in enumerate(uniq):
        sel = np.where(batch_np == g)[0]
        sub = pos_np[sel]
        tree = cKDTree(sub)
        _, idx = tree.query(sub, k=k + 1)
        nbr = idx[:, 1 : k + 1]
        gsrc = np.repeat(sel, k)
        gdst = sel[nbr.reshape(-1)]
        src_list.append(gsrc)
        dst_list.append(gdst)
    edges_src = np.concatenate(src_list)
    edges_dst = np.concatenate(dst_list)
    return _to_edge_index(edges_src, edges_dst)


def build_radius_graph(
    pos: torch.Tensor,
    radius: float,
    batch: torch.Tensor | None = None,
    max_neighbors: int = 64,
    use_torch_geometric: bool = False,
) -> torch.Tensor:
    """Return a (2, E) directed radius edge index (edges within ``radius``)."""
    if use_torch_geometric:
        try:
            from torch_geometric.nn import radius_graph  # type: ignore

            return radius_graph(
                pos, r=radius, batch=batch, loop=False, max_num_neighbors=max_neighbors
            )
        except Exception as exc:  # pragma: no cover
            print(f"[graph] torch-geometric radius_graph unavailable, using cKDTree ({exc})")

    pos_np = pos.detach().cpu().numpy()
    if batch is None:
        tree = cKDTree(pos_np)
        nbrs = tree.query_ball_point(pos_np, r=radius)
        src_list = []
        dst_list = []
        for i, nbr in enumerate(nbrs):
            nbr = np.asarray(nbr)
            nbr = nbr[nbr != i]
            if nbr.size:
                src_list.append(np.full(nbr.size, i))
                dst_list.append(nbr)
        if not src_list:
            return torch.empty((2, 0), dtype=torch.long)
        return _to_edge_index(np.concatenate(src_list), np.concatenate(dst_list))

    batch_np = batch.detach().cpu().numpy()
    uniq, _ = np.unique(batch_np, return_index=True)
    src_list, dst_list = [], []
    for g in uniq:
        sel = np.where(batch_np == g)[0]
        sub = pos_np[sel]
        tree = cKDTree(sub)
        nbrs = tree.query_ball_point(sub, r=radius)
        for local_i, nbr in enumerate(nbrs):
            nbr = np.asarray(nbr)
            nbr = nbr[nbr != local_i]
            if nbr.size:
                src_list.append(np.full(nbr.size, sel[local_i]))
                dst_list.append(sel[nbr])
    if not src_list:
        return torch.empty((2, 0), dtype=torch.long)
    return _to_edge_index(np.concatenate(src_list), np.concatenate(dst_list))


def construct_cosmic_graph(
    particles: dict[str, np.ndarray],
    k: int = 8,
    radius: float | None = None,
    use_torch_geometric: bool = False,
    query_batch: int | None = None,
) -> dict[str, torch.Tensor]:
    """Wrap particle data into a torch (pos, masses, velocities, edges, target) bundle.

    If ``radius`` is given, a radius graph is built; otherwise a ``k``-NN graph.
    ``query_batch`` bounds the cKDTree query size (important for millions of nodes).
    Node features are initialised as ``[log(1+rho), velocity_dispersion]`` per the
    manuscript's data representation.
    """
    pos = torch.from_numpy(particles["pos"]).float()
    mass = torch.from_numpy(particles["mass"]).float()
    velocity = torch.from_numpy(particles["velocity"]).float()
    true_density = torch.from_numpy(particles["true_density"]).float()

    if radius is not None:
        edge_index = build_radius_graph(pos, radius, use_torch_geometric=use_torch_geometric)
    else:
        edge_index = build_knn_graph(pos, k=k, use_torch_geometric=use_torch_geometric, query_batch=query_batch)

    # Node features: log(1 + rho) and local velocity dispersion.
    rho = true_density
    vel_disp = velocity.std(dim=0, keepdim=True).expand_as(velocity).norm(dim=1, keepdim=True)
    x = torch.cat([torch.log1p(rho).unsqueeze(1), vel_disp], dim=1)

    return {
        "pos": pos,
        "mass": mass,
        "velocity": velocity,
        "true_density": true_density,
        "x": x,
        "edge_index": edge_index,
    }
