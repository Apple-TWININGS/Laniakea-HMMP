"""Sparse graph attention (Transformer encoder layer on the existing edge graph).

This is the "HMMP + Sparse Transformer" hybrid from the architecture note: the
Barnes-Hut multipole / GNN already encode the physical (Newtonian) field; a shallow
graph-attention block on top performs cross-node *semantic* refinement without the
O(N^2) cost of a dense Transformer. The attention is masked to the existing sparse
``edge_index`` (kNN + BH interaction edges), so it is O(N log N) / O(N * degree),
never O(N^2), and is batched by ``edge_chunk`` to bound memory.

Standard graph-attention (GAT-style) on a sparse edge set:
    for each edge (i->j):  att = softmax_j( a^T [Wq h_i || Wk h_j] )
    h'_i = sum_j att_ij * Wv h_j
The message passing is parallelised over edges and accumulated with index_add_.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class SparseGraphAttention(nn.Module):
    def __init__(self, hidden_dim: int, heads: int = 4, edge_chunk: int | None = None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.heads = heads
        self.edge_chunk = edge_chunk
        d = hidden_dim
        self.Wq = nn.Linear(d, d)
        self.Wk = nn.Linear(d, d)
        self.Wv = nn.Linear(d, d)
        # Attention logit = a^T [Wq h_i || Wk h_j] (concat of 2*d).
        self.a = nn.Linear(2 * d, heads)
        self.out = nn.Linear(d, d)
        self.norm1 = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.SiLU(), nn.Linear(4 * d, d))

    def forward(self, h: torch.Tensor, pos: torch.Tensor, edge_index: torch.Tensor,
                edge_slice: torch.Tensor | None = None) -> torch.Tensor:
        """Message-passing attention over ``edge_index``.

        ``h`` is this rank's full feature tensor (full N in single-GPU, or the rank's
        shard in distributed mode; cross-shard neighbours are resolved by the caller's
        all_gather). Returns updated features of the same shape as ``h``.
        """
        edges = edge_slice if edge_slice is not None else edge_index
        src, dst = edges[0], edges[1]
        n = h.shape[0]

        q = self.Wq(h)  # (n, d)
        k = self.Wk(h)
        v = self.Wv(h)
        heads = self.heads

        out = torch.zeros_like(h)
        chunk = self.edge_chunk or edges.shape[1]
        # Softmax normaliser per destination node (= sum of attention over its senders).
        att_denom = torch.zeros(n, 1, device=h.device)
        for b in range(0, edges.shape[1], chunk):
            s, d = src[b : b + chunk], dst[b : b + chunk]
            qi = q[s]  # (B, d)
            kj = k[d]  # (B, d)
            logits = self.a(torch.cat([qi, kj], dim=-1))  # (B, heads)
            logits = logits / (self.hidden_dim ** 0.5)
            # Softmax across the *sender* edges of each dst node: aggregate into denom.
            att_denom.index_add_(0, d, logits.exp().sum(-1, keepdim=True))
        # Normalised attention = exp(logit) / denom[dst]; message = att * v[dst].
        for b in range(0, edges.shape[1], chunk):
            s, d = src[b : b + chunk], dst[b : b + chunk]
            qi = q[s]
            kj = k[d]
            logits = self.a(torch.cat([qi, kj], dim=-1))  # (B, heads)
            logits = logits / (self.hidden_dim ** 0.5)
            att = torch.exp(logits) / att_denom[d].clamp_min(1e-6)  # (B, heads)
            # Message = att (B, heads) * v[d] (B, d) : expand heads over channels.
            per_head = v[d]  # (B, d)
            # Split d into heads channels: (B, heads, d/heads)
            dvd = per_head.view(-1, heads, self.hidden_dim // heads)
            attm = att.unsqueeze(-1)  # (B, heads, 1)
            msg = (attm * dvd).view(-1, self.hidden_dim)  # (B, d)
            out.index_add_(0, s, msg)

        attended = self.out(out)
        h = self.norm1(h + attended)
        h = self.norm2(h + self.ff(h))
        return h
