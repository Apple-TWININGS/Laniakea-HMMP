"""HMMP: Hierarchical Multipole Message Passing model.

The model partitions each node's interactions into:
  * **near field**  -- direct pairwise gravitational messages on graph edges, and
  * **far field**   -- multipole-approximated contributions from octree cell centres.

The far field uses a **sparse** Barnes-Hut interaction list (O(N log N) memory)
instead of a dense ``(N, K)`` matrix, so HMMP scales to millions of nodes. Both
fields are differentiable: the tree structure is fixed by the positions, while the
multipole moments (monopole + COM, optionally quadrupole) depend on node masses
through which gradients flow.

The Barnes-Hut tree is cached by ``(position signature)``: it is rebuilt only when
the input positions actually change, which is never across training epochs for a
fixed snapshot.
"""

from __future__ import annotations

import torch
from torch import nn

from .barnes_hut import BarnesHutTree
from .gravity import GravitationalMessage
from .grad_utils import compute_acceleration


class HMMPLayer(nn.Module):
    """One HMMP message-passing layer: near field (edges) + far field (multipole)."""

    def __init__(
        self,
        node_dim: int = 2,
        hidden_dim: int = 64,
        use_learned: bool = True,
        softening: float = 1e-4,
        use_quadrupole: bool = True,
        far_batch: int = 1 << 20,
    ):
        super().__init__()
        self.use_quadrupole = use_quadrupole
        self.far_batch = far_batch
        self.gravity = GravitationalMessage(
            node_dim=node_dim, hidden_dim=hidden_dim, use_learned=use_learned, softening=softening
        )
        # New node features: [old_feats | near_acc | far_acc | old_feats].
        in_dim = node_dim + 3 + 3 + node_dim
        self.update = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, node_dim),
        )

    def far_field_acceleration(
        self,
        tree: BarnesHutTree,
        moments: dict[str, torch.Tensor],
        pos: torch.Tensor,
        mass: torch.Tensor,
        theta: float = 0.5,
        interaction_list: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Sparse multipole far-field acceleration per node (O(N log N) memory).

        Only the cells that satisfy the Barnes-Hut opening criterion contribute,
        gathered from the precomputed interaction list. The contribution is computed
        in batches so the transient tensor stays bounded regardless of tree size.
        """
        device = pos.device
        com = moments["com"].to(device)
        total_mass = moments["total_mass"].to(device)

        if interaction_list is None:
            src, cell = tree.build_interaction_list(theta=theta, device=device)
        else:
            src, cell = interaction_list
            src = src.to(device)
            cell = cell.to(device)

        n = pos.shape[0]
        far_acc = torch.zeros(n, 3, device=device)

        if self.use_quadrupole:
            quad = moments["quadrupole"].to(device)

        for b in range(0, src.numel(), self.far_batch):
            s = src[b : b + self.far_batch]
            c = cell[b : b + self.far_batch]
            if s.numel() == 0:
                break
            diff = pos[s] - com[c]  # (B,3)
            dist_sq = (diff * diff).sum(-1) + 1e-8  # (B,)
            dist = dist_sq.sqrt()
            inv_r3 = dist_sq.rsqrt() ** 3
            mono = total_mass[c].unsqueeze(-1) * diff * inv_r3.unsqueeze(-1)  # (B,3)

            if self.use_quadrupole:
                rhat = diff / dist.unsqueeze(-1)
                qrr = torch.einsum("bIJ,bI,bJ->b", quad[c], rhat, rhat)  # (B,)
                mono = mono + 0.5 * (qrr.unsqueeze(-1) * inv_r3.unsqueeze(-1)) * rhat

            far_acc = far_acc.index_add_(0, s, mono)

        return far_acc

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        mass: torch.Tensor,
        edge_index: torch.Tensor,
        tree: BarnesHutTree,
        moments: dict[str, torch.Tensor],
        theta: float = 0.5,
        interaction_list: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        near_msgs = self.gravity(x, pos, mass, edge_index)  # (E,3)
        near_acc = compute_acceleration(near_msgs, edge_index, pos.shape[0])  # (N,3)
        far_acc = self.far_field_acceleration(
            tree, moments, pos, mass, theta=theta, interaction_list=interaction_list
        )  # (N,3)

        feat = torch.cat([x, near_acc, far_acc, x], dim=-1)
        return self.update(feat)


class HMMP(nn.Module):
    """Full HMMP network: build tree -> N layers of near/far message passing -> density head."""

    def __init__(
        self,
        node_dim: int = 2,
        hidden_dim: int = 64,
        n_layers: int = 3,
        max_leaf: int = 16,
        max_depth: int = 24,
        theta: float = 0.5,
        use_learned: bool = True,
        use_quadrupole: bool = True,
        softening: float = 1e-4,
        far_batch: int = 1 << 20,
    ):
        super().__init__()
        self.node_dim = node_dim
        self.n_layers = n_layers
        self.theta = theta
        self.max_leaf = max_leaf
        self.max_depth = max_depth
        self.use_learned = use_learned
        self.use_quadrupole = use_quadrupole

        self.encoder = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.SiLU())
        self.layers = nn.ModuleList(
            [
                HMMPLayer(
                    node_dim=hidden_dim,
                    hidden_dim=hidden_dim,
                    use_learned=use_learned,
                    softening=softening,
                    use_quadrupole=use_quadrupole,
                    far_batch=far_batch,
                )
                for _ in range(n_layers)
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

        # Cache the tree + interaction list so we never rebuild them across epochs
        # of the same (identical) position tensor. Keyed by data_ptr + shape + size:
        # O(1), no device sync, correct because the trainer reuses the same tensor.
        self._cache_ptr: int | None = None
        self._cache_shape: tuple | None = None
        self._cache_size: float | None = None
        self._cache_theta: float | None = None
        self._cache_pos_ref: torch.Tensor | None = None
        self._tree: BarnesHutTree | None = None
        self._interaction: tuple[torch.Tensor, torch.Tensor] | None = None

    def build_tree(self, pos: torch.Tensor, center: torch.Tensor, size: float) -> BarnesHutTree:
        tree = BarnesHutTree(
            pos, center=center, size=size, max_leaf=self.max_leaf, max_depth=self.max_depth
        )
        return tree

    def _get_tree_and_list(
        self, pos: torch.Tensor, center: torch.Tensor, size: float
    ) -> tuple[BarnesHutTree, tuple[torch.Tensor, torch.Tensor]]:
        # Keep a reference to the cache key so the tensor is not garbage-collected
        # and its data_ptr is not reused by a different tensor.
        same = (
            self._tree is not None
            and self._cache_ptr == pos.data_ptr()
            and self._cache_shape == tuple(pos.shape)
            and self._cache_size == size
            and self._cache_theta == self.theta
        )
        if same:
            return self._tree, self._interaction  # type: ignore[return-value]
        tree = self.build_tree(pos, center=center, size=size)
        interaction = tree.build_interaction_list(theta=self.theta, device=pos.device)
        self._tree = tree
        self._interaction = interaction
        self._cache_ptr = pos.data_ptr()
        self._cache_shape = tuple(pos.shape)
        self._cache_size = size
        self._cache_theta = self.theta
        self._cache_pos_ref = pos
        return tree, interaction

    def forward(
        self,
        pos: torch.Tensor,
        mass: torch.Tensor,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        center: torch.Tensor,
        size: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(pred_log_density, far_field_acc, n_interactions)``."""
        tree, interaction = self._get_tree_and_list(pos, center, size)
        moments = tree.moments(mass)

        h = self.encoder(x)
        last_far = None
        for layer in self.layers:
            h = layer(h, pos, mass, edge_index, tree, moments, theta=self.theta, interaction_list=interaction)
            last_far = layer.far_field_acceleration(
                tree, moments, pos, mass, theta=self.theta, interaction_list=interaction
            )

        pred_log_density = self.head(h).squeeze(-1)
        n_int = interaction[0].numel()
        return pred_log_density, last_far, torch.tensor(n_int, dtype=torch.float32, device=pos.device)
