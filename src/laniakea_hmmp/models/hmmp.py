"""HMMP: Hierarchical Multipole Message Passing model.

The model partitions each node's interactions into:
  * **near field**  -- direct pairwise gravitational messages on graph edges, and
  * **far field**   -- multipole-approximated contributions from octree cell centres.

Both fields are differentiable: the tree structure is fixed by the positions, while
the multipole moments (monopole + COM, optionally quadrupole) depend on node masses
through which gradients flow. A small head maps the accumulated physical features to
a reconstructed (log) density per node.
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
    ):
        super().__init__()
        self.use_quadrupole = use_quadrupole
        self.gravity = GravitationalMessage(
            node_dim=node_dim, hidden_dim=hidden_dim, use_learned=use_learned, softening=softening
        )
        # New node features: [old_feats | near_acc | far_acc | new_feats].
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
    ) -> torch.Tensor:
        """Monopole(+COM, optionally quadrupole) far-field acceleration per node.

        Uses the Barnes-Hut opening criterion ``size / dist < theta`` to decide
        whether an internal cell is far enough to approximate with its multipole.
        """
        device = pos.device
        com = moments["com"].to(device)
        total_mass = moments["total_mass"].to(device)
        cell_center = torch.from_numpy(tree.cell_center).to(device).float()
        cell_size = torch.from_numpy(tree.cell_size).to(device).float()

        n = pos.shape[0]
        K = cell_center.shape[0]

        # Distance from each node to every cell centre.
        diff = pos.unsqueeze(1) - com.unsqueeze(0)  # (N,K,3)
        dist_sq = (diff * diff).sum(-1)  # (N,K)
        dist = dist_sq.sqrt() + 1e-8

        # Opening criterion: a cell is approximated by its multipole only if it is
        # far enough (size/dist < theta). Near cells (including the particle's own
        # leaf cell at tiny distance) are handled by direct graph edges, not the
        # multipole, so they must be excluded here.
        open_cell = (cell_size.unsqueeze(0) / (dist + 1e-12)) < theta

        # Monopole acceleration from cell centre-of-mass:  a = m * (com - x)/|...|^3
        inv_r3 = (dist_sq + 1e-8).rsqrt() ** 3
        mono = total_mass.unsqueeze(0).unsqueeze(-1) * diff * inv_r3.unsqueeze(-1)  # (N,K,3)

        if self.use_quadrupole:
            # Quadrupole correction: a_i^Q = -0.5 * sum_{kI} Q_{kIJ} grad(1/r),
            # approximated by the dominant anisotropic term (traceless approx).
            quad = moments["quadrupole"].to(device)  # (K,3,3)
            rhat = diff / dist.unsqueeze(-1)  # (N,K,3)
            qrr = torch.einsum("kIJ,nkI,nkJ->nk", quad, rhat, rhat)  # (N,K)
            mono = mono + 0.5 * (qrr.unsqueeze(-1) * inv_r3.unsqueeze(-1)) * rhat

        far_acc = (mono * open_cell.unsqueeze(-1).float()).sum(dim=1)  # (N,3)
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
    ) -> torch.Tensor:
        near_msgs = self.gravity(x, pos, mass, edge_index)  # (E,3)
        near_acc = compute_acceleration(near_msgs, edge_index, pos.shape[0])  # (N,3)
        far_acc = self.far_field_acceleration(tree, moments, pos, mass, theta=theta)  # (N,3)

        feat = torch.cat([x, near_acc, far_acc, x], dim=-1)
        return self.update(feat)  # (N, node_dim)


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
                )
                for _ in range(n_layers)
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )

    def build_tree(self, pos: torch.Tensor, center: torch.Tensor, size: float) -> BarnesHutTree:
        tree = BarnesHutTree(
            pos, center=center, size=size, max_leaf=self.max_leaf, max_depth=self.max_depth
        )
        return tree

    def forward(
        self,
        pos: torch.Tensor,
        mass: torch.Tensor,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        center: torch.Tensor,
        size: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(pred_log_density, far_field_acc)``."""
        tree = self.build_tree(pos, center=center, size=size)
        moments = tree.moments(mass)

        h = self.encoder(x)
        last_far = None
        for layer in self.layers:
            h = layer(h, pos, mass, edge_index, tree, moments, theta=self.theta)
            last_far = layer.far_field_acceleration(tree, moments, pos, mass, theta=self.theta)

        pred_log_density = self.head(h).squeeze(-1)
        return pred_log_density, last_far
