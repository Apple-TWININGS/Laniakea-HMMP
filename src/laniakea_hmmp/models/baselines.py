"""Baseline models compared against HMMP in the manuscript.

All baselines share the same external contract as :class:`~laniakea_hmmp.models.hmmp.HMMP`:
``forward(pos, mass, x, edge_index, center, size) -> pred_log_density`` (density only),
so they are drop-in replacements in the training CLI. This keeps the comparison fair:
every model sees identical node features and edges and predicts the same target.

Implemented baselines:
  * GraphTransformer -- global-attention message passing (no gravity inductive bias).
  * UVNet3D          -- a 3D convolutional U-Net over the gridded density field.
  * GraphSAGE        -- sampled-neighbourhood aggregator (grid node encodings).
  * ClusterGCN       -- cluster membership propagation.
  * PolyFormerReg    -- ported KDD-2024 polynomial-token transformer core.
  * PolynormerReg    -- ported ICLR-2024 local + linear-global attention core.
"""

from __future__ import annotations

import torch
from torch import nn


class _EdgeAggregator(nn.Module):
    """Generic scatter-add edge message passing with a configurable message function."""

    def __init__(self, node_dim: int, hidden_dim: int, message: str = "mlp"):
        super().__init__()
        self.message = message
        if message == "mlp":
            self.mlp = nn.Sequential(
                nn.Linear(2 * node_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, node_dim)
            )

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        msg = self.mlp(torch.cat([x[src], x[dst]], dim=-1)) if self.message == "mlp" else x[src]
        agg = torch.zeros(x.shape[0], x.shape[1], device=x.device)
        agg = agg.index_add_(0, dst, msg)
        # Mean aggregation (GraphSAGE convention): normalise by in-degree so repeated
        # scatter-add does not let node features grow unboundedly.
        deg = torch.zeros(x.shape[0], 1, device=x.device)
        deg = deg.index_add_(0, dst, torch.ones_like(dst, dtype=torch.float32).unsqueeze(-1))
        agg = agg / deg.clamp_min(1.0)
        return x + agg


class GraphTransformer(nn.Module):
    """Graph Transformer baseline: multi-head **sparse** self-attention message passing.

    Uses the kNN/edge_index graph as the attention connectivity, so it is O(E) in memory
    (not O(N^2)); this is a fair, graph-aware comparison baseline for HMMP. It does not
    use a dense ``nn.TransformerEncoderLayer`` (whose full self-attention would either
    scale O(N^2) or be silently reduced to O(N) by PyTorch's flash attention).
    """

    def __init__(self, node_dim: int = 2, hidden_dim: int = 64, n_layers: int = 3, heads: int = 4,
                 edge_chunk: int | None = 500000, use_checkpoint: bool = False):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.SiLU())
        from .sparse_attn import SparseGraphAttention
        self.layers = nn.ModuleList(
            [SparseGraphAttention(hidden_dim, heads=heads, edge_chunk=edge_chunk)
             for _ in range(n_layers)]
        )
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))
        # Gradient checkpointing, same option HMMP exposes. Without this the memory
        # comparison at large N is not like-for-like: HMMP would be the only model allowed
        # to trade compute for memory, and an OOM here would look like an architectural
        # win when it is really a configuration difference.
        self.use_checkpoint = use_checkpoint

    def forward(self, pos, mass, x, edge_index, center, size):
        h = self.encoder(x)
        for layer in self.layers:
            if self.use_checkpoint and self.training:
                h = torch.utils.checkpoint.checkpoint(
                    layer, h, pos, edge_index, use_reentrant=False
                )
            else:
                h = layer(h, pos, edge_index)  # sparse attention over edge_index
        return self.head(h).squeeze(-1)


class UVNet3D(nn.Module):
    """3D convolutional U-Net over the gridded density field (no graph structure)."""

    def __init__(self, grid_n: int = 64, channels: int = 32):
        super().__init__()
        self.grid_n = grid_n

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv3d(cin, cout, 3, padding=1),
                nn.SiLU(),
                nn.Conv3d(cout, cout, 3, padding=1),
                nn.SiLU(),
            )

        self.enc1 = block(1, channels)
        self.pool1 = nn.Conv3d(channels, 2 * channels, 4, stride=2, padding=1)
        self.enc2 = block(2 * channels, 2 * channels)
        self.pool2 = nn.Conv3d(2 * channels, 4 * channels, 4, stride=2, padding=1)
        self.enc3 = block(4 * channels, 4 * channels)
        self.up2 = nn.ConvTranspose3d(4 * channels, 2 * channels, 4, stride=2, padding=1)
        self.dec2 = block(4 * channels, 2 * channels)
        self.up1 = nn.ConvTranspose3d(2 * channels, channels, 4, stride=2, padding=1)
        self.dec1 = block(2 * channels, channels)
        self.head = nn.Conv3d(channels, 1, 1)

    def forward(self, pos, mass, x, edge_index, center, size):
        # Build a low-res density grid from masses (mean in cells) as input.
        n = pos.shape[0]
        grid = torch.zeros((1, 1, self.grid_n, self.grid_n, self.grid_n), device=pos.device)
        li = torch.clip((pos * self.grid_n).long() % self.grid_n, 0, self.grid_n - 1)
        idx = li[:, 0] * self.grid_n * self.grid_n + li[:, 1] * self.grid_n + li[:, 2]
        flat = grid.view(-1)
        flat = flat.index_put_((idx,), mass, accumulate=True)
        grid = flat.view(1, 1, self.grid_n, self.grid_n, self.grid_n)

        f1 = self.enc1(grid)
        f2 = self.enc2(self.pool1(f1))
        f3 = self.enc3(self.pool2(f2))
        d2 = self.dec2(torch.cat([self.up2(f3), f2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), f1], dim=1))
        out = self.head(d1)  # (1,1,G,G,G)
        # Map back to per-particle density via the same bins.
        li = torch.clip((pos * self.grid_n).long() % self.grid_n, 0, self.grid_n - 1)
        vals = out[0, 0, li[:, 0], li[:, 1], li[:, 2]]
        # Predictions must be in log-density space (the target is log1p(density)); clip
        # the positive density estimate and take log1p to keep the MSE on-scale.
        return torch.log1p(vals.clamp_min(0.0))


class GraphSAGE(nn.Module):
    """GraphSAGE baseline: neighbourhood aggregation pooled from edge index."""

    def __init__(self, node_dim: int = 2, hidden_dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.SiLU())
        self.aggs = nn.ModuleList(
            [_EdgeAggregator(hidden_dim, hidden_dim, message="mlp") for _ in range(n_layers)]
        )
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, pos, mass, x, edge_index, center, size):
        h = self.encoder(x)
        for agg in self.aggs:
            h = agg(h, edge_index)
        # Predictions live in log-density space; clamp to the plausible target range so
        # the MSE stays on-scale (unbounded regression heads can diverge early).
        return self.head(h).squeeze(-1).clamp(-5.0, 9.0)


class ClusterGCN(nn.Module):
    """Cluster-GCN baseline: propagate cluster assignments (kNN clusters) as messages.

    We approximate cluster structure with the graph edges (edge-of-cluster identity),
    which is the hash-free version of the reference; it remains a strong scalable
    baseline with limited receptive field.
    """

    def __init__(self, node_dim: int = 2, hidden_dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.SiLU())
        self.aggs = nn.ModuleList(
            [_EdgeAggregator(hidden_dim, hidden_dim, message="mlp") for _ in range(n_layers)]
        )
        self.head = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, 1))

    def forward(self, pos, mass, x, edge_index, center, size):
        h = self.encoder(x)
        for agg in self.aggs:
            h = agg(h, edge_index)
            h = h / (h.norm(dim=-1, keepdim=True) + 1e-8)  # cluster normalisation
        return self.head(h).squeeze(-1)


# Modern (2024) scalable-graph-learning baselines, ported onto the same contract.
# See models/modern_baselines.py for exactly what was reproduced from each paper
# and what had to change to fit node-level regression on a 3D kNN graph.
from .modern_baselines import PolyFormerReg, PolynormerReg  # noqa: E402

BASELINES = {
    "graph_transformer": GraphTransformer,
    "uvnet3d": UVNet3D,
    "graphsage": GraphSAGE,
    "clustergcn": ClusterGCN,
    "polyformer": PolyFormerReg,
    "polynormer": PolynormerReg,
}


def get_baseline(name: str, **kwargs) -> nn.Module:
    """Instantiate a baseline model by name, forwarding only the kwargs each model accepts."""
    import inspect

    key = name.lower().replace("-", "_").replace(" ", "_")
    if key not in BASELINES:
        raise ValueError(f"Unknown baseline '{name}'. Options: {list(BASELINES)}")
    cls = BASELINES[key]
    # Filter kwargs to those accepted by the constructor signature (so e.g. grid_n only
    # reaches UVNet3D, node_dim/hidden_dim reach the graph models).
    sig = inspect.signature(cls.__init__)
    accepted = {p for p in sig.parameters if p != "self"}
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    return cls(**filtered)
