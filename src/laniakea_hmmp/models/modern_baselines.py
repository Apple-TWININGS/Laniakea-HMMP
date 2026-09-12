"""Modern (2024) scalable-graph-learning baselines, ported onto this repo's contract.

Both classes here are **our ports of a published architectural core**, not the
authors' reference code. The reference implementations are written against
PyTorch Geometric + `torch_sparse` and against the `ogbn-*` node-classification
pipeline; neither dependency is installed in the training environment, and both
targets are 10-class classification rather than node-level density regression.
What is reproduced here is therefore the *mechanism* each paper contributes,
re-expressed in pure PyTorch so that it can consume the identical kNN graph,
features, split and loss as HMMP and the other baselines. Every such port is
reported as "ported core" wherever its numbers appear.

  * :class:`PolyFormerReg` -- KDD 2024, *PolyFormer: Scalable Node-wise Filters
    via Polynomial Transformer*. Mechanism: express a node-wise filter as a
    polynomial of the normalised adjacency applied to the **input features**
    (the monomial basis ``[x, A x, ..., A^K x]``), then let a transformer mix
    information *across the K polynomial tokens* rather than across nodes, which
    makes the layer O(N K^2) instead of O(N^2). Faithful details kept from the
    original: the basis uses ``gcn_norm`` (symmetric normalisation *with*
    self-loops), one shared ``Linear(num_features, hidden)`` lifts every token,
    and the attention scores are ``tanh``-squashed with a learned per-head bias
    schedule over token index weighted by ``(j+1)^{-q}``.

  * :class:`PolynormerReg` -- ICLR 2024, *Polynormer: Polynomial-Expressive
    Graph Transformer*. Mechanism: alternate a local attention layer with a
    *linear* global attention layer computed by the kernel trick (no N x N
    matrix is ever formed), fused by a learned per-layer ``beta`` gate. Kept
    from the original: the local layer is GAT-style with ``concat`` heads and no
    self-loops in the attention; the global layer shrinks ``k`` and ``v`` with a
    sigmoid then accumulates ``sum_n k_n v_n^T`` and ``sum_n k_n`` so that
    ``sum_n k_n v_n^T q_i / (sum_n k_n . q_i)`` is O(N); the per-layer outputs
    are summed (transformer-style cumulative readout) and the ``beta`` gate
    interpolates between the pre-activation skip and the LayerNorm branch.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------------------------------------
# shared graph utilities (pure torch; no torch_sparse / torch_geometric)
# ---------------------------------------------------------------------------


def _prep_features(x: torch.Tensor, mode: str) -> torch.Tensor:
    """Input-scale preconditioning for the ported models.

    Both reference pipelines define their input as *processed* features --
    PolyFormer and Polynormer each load their datasets with
    ``T.NormalizeFeatures()`` -- whereas the HMMP harness hands every model the
    raw node features ``[log1p(rho), velocity_dispersion]``. The second column is
    a physical velocity dispersion with a dynamic range of ~0-349, so a
    polynomial propagation of it reaches ~740 by K=8 and the raw-feature port
    diverges. Reproducing the reference preprocessing is therefore part of
    reproducing the reference block, not an extra favour granted to it.

    ``mode``:
      * ``"row"``      -- exactly ``T.NormalizeFeatures()``: divide each row by
                          its sum, with the sum clamped below at 1.
      * ``"standard"`` -- per-column standardisation (zero mean, unit variance)
                          over all nodes, matching the transductive
                          full-graph setting both papers train in. Used because
                          row-normalisation on two features of very different
                          magnitude would reduce the density column to ~0.1% of
                          the row and effectively discard it.
      * ``"none"``     -- raw features.
    """
    if mode == "none":
        return x
    if mode == "row":
        return x / x.sum(dim=-1, keepdim=True).clamp_(min=1.0)
    if mode == "standard":
        return (x - x.mean(0, keepdim=True)) / x.std(0, keepdim=True).clamp_min(1e-6)
    raise ValueError(f"unknown feature_norm '{mode}' (expected none|row|standard)")


def _segment_softmax(scores: torch.Tensor, dst: torch.Tensor, n: int) -> torch.Tensor:
    """Numerically stable softmax of ``scores[e]`` grouped by ``dst[e]``."""
    out_max = scores.new_full((n, scores.shape[1]), float("-inf"))
    idx = dst.unsqueeze(-1).expand_as(scores)
    out_max.scatter_reduce_(0, idx, scores, reduce="amax", include_self=True)
    exp = torch.exp(scores - out_max[dst])
    denom = torch.zeros_like(out_max).scatter_add_(0, idx, exp)
    return exp / denom[dst].clamp_min(1e-30)


def _sym_norm_edges(edge_index: torch.Tensor, n: int, dtype: torch.dtype):
    """Symmetric-normalised adjacency *with* self-loops, as ``gcn_norm`` produces it.

    Returns ``(src, dst, weight)`` with ``weight = 1/sqrt(d_i d_j)``, so that
    ``A_hat x`` is ``index_add(dst, weight * x[src])``.
    """
    loop = torch.arange(n, device=edge_index.device)
    src = torch.cat([edge_index[0], loop])
    dst = torch.cat([edge_index[1], loop])
    deg = torch.zeros(n, device=edge_index.device, dtype=dtype).index_add_(
        0, dst, torch.ones_like(dst, dtype=dtype)
    )
    dinv = deg.clamp_min(1.0).pow(-0.5)
    return src, dst, dinv[src] * dinv[dst]


# ---------------------------------------------------------------------------
# PolyFormer (KDD 2024) -- polynomial token transformer, ported core
# ---------------------------------------------------------------------------


class _PolyAttn(nn.Module):
    """Token-wise attention over the K+1 polynomial bases (PolyAttn, ported)."""

    def __init__(self, hidden: int, k_tokens: int, n_head: int, multi: float, q: float,
                 dprate: float):
        super().__init__()
        self.k_tokens = k_tokens
        self.n_head = n_head
        self.d_head = hidden // n_head
        self.dprate = dprate
        self.norm = nn.LayerNorm(hidden)
        # One channel-mixing MLP per token index -- this is the "node-wise filter"
        # parameterisation: the polynomial coefficients are learned per token.
        self.token_wise_network = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(hidden, int(hidden * multi)),
                    nn.ReLU(),
                    nn.Linear(int(hidden * multi), hidden),
                )
                for _ in range(k_tokens)
            ]
        )
        self.W_Q = nn.Linear(hidden, n_head * self.d_head, bias=False)
        self.W_K = nn.Linear(hidden, n_head * self.d_head, bias=False)
        self.bias_scale = nn.Parameter(torch.ones(n_head, k_tokens))
        # Fixed (j+1)^-q decay over token index; only the per-head scale is learned.
        self.register_buffer(
            "bias", torch.tensor([((j + 1) ** q) ** (-1) for j in range(k_tokens)])
        )

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        # src: [B, K+1, H]
        origin = src
        src = self.norm(src)
        token = torch.stack(
            [layer(src[:, i, :]) for i, layer in enumerate(self.token_wise_network)], dim=1
        )
        value = src
        query = self.W_Q(token)
        key = self.W_K(token)
        b, k, _ = query.shape
        q_heads = query.view(b, k, self.n_head, self.d_head).transpose(1, 2)
        k_heads = key.view(b, k, self.n_head, self.d_head).transpose(1, 2)
        v_heads = value.view(b, k, self.n_head, -1).transpose(1, 2)
        scores = torch.matmul(q_heads, k_heads.transpose(-2, -1)) / (self.d_head**0.5)
        scores = torch.tanh(scores)
        mask = torch.einsum("hk,k->hk", self.bias_scale, self.bias.to(src.device))
        scores = torch.einsum("bhdk,hk->bhdk", scores, mask)
        scores = F.dropout(scores, p=self.dprate, training=self.training)
        ctx = torch.matmul(scores, v_heads)
        ctx = ctx.transpose(1, 2).contiguous().view(b, k, -1)
        return F.dropout(ctx, p=self.dprate, training=self.training) + origin


class _PolyFFN(nn.Module):
    def __init__(self, hidden: int, ffn_dim: int, dprate: float):
        super().__init__()
        self.dprate = dprate
        self.norm = nn.LayerNorm(hidden)
        self.net = nn.Sequential(
            nn.Linear(hidden, ffn_dim), nn.GELU(), nn.Linear(ffn_dim, hidden)
        )

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        origin = src
        src = self.norm(src)
        src = self.net(src)
        return F.dropout(src, p=self.dprate, training=self.training) + origin


class _PolyFormerBlock(nn.Module):
    def __init__(self, hidden: int, k_tokens: int, n_head: int, multi: float, q: float,
                 d_ffn: int, dprate: float):
        super().__init__()
        self.attn = _PolyAttn(hidden, k_tokens, n_head, multi, q, dprate)
        self.ffn = _PolyFFN(hidden, d_ffn, dprate)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.attn(src))


class PolyFormerReg(nn.Module):
    """Ported PolyFormer core, adapted to node-level density regression.

    Extra knobs that the original does not have, and why they exist here:
      * ``chunk`` -- the original is fed precomputed packed bases and never holds
        more than one batch of nodes in the token stage. Here every node is in
        one graph, so the ``[N, K+1, hidden]`` token tensor (10.6 GB at 2.3M
        nodes, K=8, hidden=128) is built chunk-by-chunk and, with
        ``use_checkpoint``, recomputed in the backward pass instead of stored.
      * ``node_dim``/regression head -- the original ends in ``log_softmax`` over
        classes; here the token sum is linearly mapped to one scalar.
    """

    def __init__(self, node_dim: int = 2, hidden_dim: int = 64, n_layers: int = 3,
                 K: int = 8, n_head: int = 4, multi: float = 0.5, q: float = 1.0,
                 d_ffn: int | None = None, dprate: float = 0.0, dropout: float = 0.0,
                 edge_chunk: int = 200000, use_checkpoint: bool = True,
                 feature_norm: str = "standard", **kwargs):
        super().__init__()
        self.k_tokens = K + 1
        self.chunk = int(edge_chunk)
        self.use_checkpoint = use_checkpoint
        self.dropout = dropout
        self.feature_norm = feature_norm
        self.lift = nn.Linear(node_dim, hidden_dim)
        self.blocks = nn.ModuleList(
            [
                _PolyFormerBlock(
                    hidden_dim, self.k_tokens, n_head, multi, q,
                    d_ffn or 2 * hidden_dim, dprate,
                )
                for _ in range(n_layers)
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )

    def _basis(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Monomial basis ``[x, A x, ..., A^K x]`` as ``[K+1, N, d]``.

        The basis depends only on data (features and graph), never on a
        parameter, so it is built without autograd: this is what keeps the
        polynomial propagation from accumulating a K-deep activation trace.
        """
        n = x.shape[0]
        src, dst, w = _sym_norm_edges(edge_index, n, x.dtype)
        with torch.no_grad():
            outs = [x]
            cur = x
            for _ in range(self.k_tokens - 1):
                cur = torch.zeros_like(cur).index_add_(0, dst, w.unsqueeze(-1) * cur[src])
                outs.append(cur)
            return torch.stack(outs, dim=0)

    def _forward_chunk(self, tok: torch.Tensor) -> torch.Tensor:
        for blk in self.blocks:
            tok = blk(tok)
        return self.head(torch.sum(tok, dim=1)).squeeze(-1)

    def forward(self, pos, mass, x, edge_index, center, size):
        basis = self._basis(_prep_features(x, self.feature_norm), edge_index)
        n = x.shape[0]
        outs = []
        for start in range(0, n, self.chunk):
            stop = min(start + self.chunk, n)
            # [K+1, c, d] -> [c, K+1, hidden]
            tok = self.lift(basis[:, start:stop, :].permute(1, 0, 2))
            if self.use_checkpoint and self.training:
                out = torch.utils.checkpoint.checkpoint(
                    self._forward_chunk, tok, use_reentrant=False
                )
            else:
                out = self._forward_chunk(tok)
            outs.append(out)
        return torch.cat(outs, dim=0)


# ---------------------------------------------------------------------------
# Polynormer (ICLR 2024) -- linear global attention + local attention, ported core
# ---------------------------------------------------------------------------


class _GATLocal(nn.Module):
    """GATConv-equivalent local attention in pure torch (concat heads, no self-loops)."""

    def __init__(self, in_dim: int, out_dim: int, heads: int, negative_slope: float = 0.2):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.negative_slope = negative_slope
        self.W = nn.Linear(in_dim, heads * out_dim, bias=False)
        self.att_src = nn.Parameter(torch.zeros(heads, out_dim))
        self.att_dst = nn.Parameter(torch.zeros(heads, out_dim))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        n = x.shape[0]
        src, dst = edge_index[0], edge_index[1]
        wh = self.W(x).view(n, self.heads, self.out_dim)
        e = (wh * self.att_src).sum(-1)[src] + (wh * self.att_dst).sum(-1)[dst]
        e = F.leaky_relu(e, self.negative_slope)
        alpha = _segment_softmax(e, dst, n)
        out = torch.zeros(n, self.heads, self.out_dim, device=x.device, dtype=x.dtype)
        out.index_add_(0, dst, alpha.unsqueeze(-1) * wh[src])
        return out.view(n, self.heads * self.out_dim)


class _GlobalAttn(nn.Module):
    """Polynormer's global attention, computed by the kernel trick in O(N)."""

    def __init__(self, hidden_channels: int, heads: int, num_layers: int, dropout: float,
                 qk_shared: bool = True):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.heads = heads
        self.num_layers = num_layers
        self.dropout = dropout
        self.qk_shared = qk_shared
        self.h_lins = nn.ModuleList()
        if not qk_shared:
            self.q_lins = nn.ModuleList()
        self.k_lins = nn.ModuleList()
        self.v_lins = nn.ModuleList()
        self.lns = nn.ModuleList()
        for _ in range(num_layers):
            self.h_lins.append(nn.Linear(heads * hidden_channels, heads * hidden_channels))
            if not qk_shared:
                self.q_lins.append(
                    nn.Linear(heads * hidden_channels, heads * hidden_channels)
                )
            self.k_lins.append(nn.Linear(heads * hidden_channels, heads * hidden_channels))
            self.v_lins.append(nn.Linear(heads * hidden_channels, heads * hidden_channels))
            self.lns.append(nn.LayerNorm(heads * hidden_channels))
        self.lin_out = nn.Linear(heads * hidden_channels, heads * hidden_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.shape[0]
        for i in range(self.num_layers):
            h = self.h_lins[i](x)
            k = torch.sigmoid(self.k_lins[i](x)).view(seq_len, self.hidden_channels, self.heads)
            q = k if self.qk_shared else torch.sigmoid(self.q_lins[i](x)).view(
                seq_len, self.hidden_channels, self.heads
            )
            v = self.v_lins[i](x).view(seq_len, self.hidden_channels, self.heads)
            # sum_n k_n v_n^T and sum_n k_n: both are [d, heads] / [d, heads] reductions,
            # so the N x N attention matrix is never materialised.
            kv = torch.einsum("ndh,nmh->dmh", k, v)
            num = torch.einsum("ndh,dmh->nmh", q, kv)
            k_sum = torch.einsum("ndh->dh", k)
            den = torch.einsum("ndh,dh->nh", q, k_sum).unsqueeze(1)
            x = (num / den).reshape(seq_len, -1)
            x = self.lns[i](x) * h
            x = F.relu(self.lin_out(x))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class PolynormerReg(nn.Module):
    """Ported Polynormer core, adapted to node-level density regression.

    ``heads * hidden_dim`` is the working width, exactly as in the original, so
    the default ``heads=1`` gives the same width as every other baseline in the
    comparison. ``n_layers`` is the original's ``local_layers``.
    """

    def __init__(self, node_dim: int = 2, hidden_dim: int = 64, n_layers: int = 3,
                 heads: int = 1, global_layers: int = 2, beta: float = 0.5,
                 in_dropout: float = 0.15, dropout: float = 0.5,
                 global_dropout: float = 0.5, edge_chunk: int = 200000,
                 use_checkpoint: bool = True, feature_norm: str = "standard", **kwargs):
        super().__init__()
        self.heads = heads
        self.in_drop = in_dropout
        self.dropout = dropout
        self.use_checkpoint = use_checkpoint
        self.feature_norm = feature_norm
        width = heads * hidden_dim
        self.lin_in = nn.Linear(node_dim, width)
        self.betas = nn.Parameter(torch.ones(n_layers, width) * beta)
        self.h_lins = nn.ModuleList([nn.Linear(width, width) for _ in range(n_layers)])
        self.local_convs = nn.ModuleList(
            [_GATLocal(width, hidden_dim, heads) for _ in range(n_layers)]
        )
        self.lins = nn.ModuleList([nn.Linear(width, width) for _ in range(n_layers)])
        self.lns = nn.ModuleList([nn.LayerNorm(width) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(width)
        self.global_attn = _GlobalAttn(hidden_dim, heads, global_layers, global_dropout)
        self.pred_global = nn.Linear(width, 1)

    def forward(self, pos, mass, x, edge_index, center, size):
        x = _prep_features(x, self.feature_norm)
        x = F.dropout(x, p=self.in_drop, training=self.training)
        x = self.lin_in(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x_local = 0
        for i, conv in enumerate(self.local_convs):
            h = F.relu(self.h_lins[i](x))
            if self.use_checkpoint and self.training:
                step = torch.utils.checkpoint.checkpoint(
                    conv, x, edge_index, use_reentrant=False
                )
            else:
                step = conv(x, edge_index)
            x = step + self.lins[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            beta = self.betas[i].unsqueeze(0)
            x = (1 - beta) * self.lns[i](h * x) + beta * x
            x_local = x_local + x
        return self.pred_global(self.global_attn(self.ln(x_local))).squeeze(-1)


# ---------------------------------------------------------------------------
# registry
# ---------------------------------------------------------------------------

MODERN_BASELINES = {
    "polyformer": PolyFormerReg,
    "polynormer": PolynormerReg,
}
