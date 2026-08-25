"""Differentiable Barnes-Hut octree and multipole moments.

Core of HMMP. The tree *structure* is a pure function of the fixed input positions,
so it is built once without autograd. Differentiability flows through the
**multipole moments**, which are weighted sums of node masses (learnable / node
features) aggregated bottom-up over the tree. That lets gradients back-propagate
through the far-field approximation, which is exactly what makes HMMP a learned,
differentiable surrogate of the O(N^2) force summation.

Two performance-critical pieces live here:
  * ``moments`` -- vectorised bottom-up multipole aggregation (a few depth-level
    scatter-adds, not a Python loop over every cell).
  * ``build_interaction_list`` -- a vectorised Barnes-Hut descent that produces a
    **sparse** list of ``(node, cell)`` far-field interactions (O(N log N)), instead
    of a dense ``(N, K)`` matrix. This is what lets HMMP scale to millions of nodes.

Classical error analysis reference:
  Barnes, J. & Hut, P. (1986), "A hierarchical O(N log N) force-calculation
  algorithm", Nature 324, 446-449.
"""

from __future__ import annotations

import numpy as np
import torch

__all__ = ["BarnesHutTree", "multipole_moments_from_tree", "exact_force"]


def _morton_interleave(points: np.ndarray, bits: int = 12) -> np.ndarray:
    """Morton (Z-order) code for points in [0,1)^3, bit-interleaved into int64."""
    max_code = (1 << bits) - 1
    xi = np.clip(points[:, 0], 0.0, 1.0 - 1e-12) * (max_code + 1)
    yi = np.clip(points[:, 1], 0.0, 1.0 - 1e-12) * (max_code + 1)
    zi = np.clip(points[:, 2], 0.0, 1.0 - 1e-12) * (max_code + 1)

    def interleave(vals: np.ndarray) -> np.ndarray:
        v = vals.astype(np.int64)
        out = np.zeros(v.shape[0], dtype=np.int64)
        for b in range(bits):
            out |= ((v >> b) & 1) << (3 * b)
        return out

    return interleave(xi) | (interleave(yi) << 1) | (interleave(zi) << 2)


class BarnesHutTree:
    """Octree over particle positions.

    Static (numpy int/float) attributes
    -----------------------------------
    pos          : (N, 3)  particle positions
    cell_center  : (K, 3)  cell geometric centres
    cell_size    : (K,)    cell side length
    cell_depth   : (K,)    depth (root = 0)
    cell_parent  : (K,)    parent index (-1 for root)
    cell_children: (K, 8)  child indices (-1 if empty)
    cell_is_leaf : (K,)    bool
    leaf_of      : (N,)    leaf-cell index per particle

    Differentiable moments, via :meth:`moments`
    -------------------------------------
    com         : (K, 3)     centre of mass
    total_mass  : (K,)       monopole moment
    quadrupole  : (K, 3, 3)  quadrupole moment about the cell COM
    """

    def __init__(
        self,
        positions: torch.Tensor,
        center: torch.Tensor,
        size: float,
        max_leaf: int = 16,
        max_depth: int = 24,
        bits: int = 12,
    ):
        self.center = center.detach().cpu()
        self.size = float(size)
        self.max_leaf = max_leaf
        self.max_depth = max_depth
        self.bits = bits

        pos_np = positions.detach().cpu().numpy().astype(np.float64)
        self.pos = pos_np
        self.n = pos_np.shape[0]

        # Normalise to [0,1)^3 for Morton ordering.
        lo = self.center.numpy() - self.size / 2.0
        norm = (pos_np - lo) / self.size
        morton = _morton_interleave(norm, bits=self.bits)
        order = np.argsort(morton, kind="stable")
        self.order = order

        self._build_tree(order, morton)

    # -- construction -----------------------------------------------------
    def _build_tree(self, order: np.ndarray, morton: np.ndarray) -> None:
        """Iteratively subdivide along the Morton-sorted particle sequence."""
        centers: list[np.ndarray] = []
        sizes: list[float] = []
        depths: list[int] = []
        parents: list[int] = []
        children: list[np.ndarray] = []
        is_leaf: list[bool] = []

        def add_node(ctr, sz, depth, parent) -> int:
            idx = len(centers)
            centers.append(ctr)
            sizes.append(sz)
            depths.append(depth)
            parents.append(parent)
            children.append(np.full(8, -1, dtype=np.int64))
            is_leaf.append(False)
            return idx

        root = add_node(self.center.numpy().copy(), self.size, 0, -1)
        stack = [(order, 0, self.center.numpy().copy(), self.size, root)]
        node_particles: dict[int, np.ndarray] = {root: order}

        while stack:
            sel, depth, ctr, sz, node = stack.pop()
            if depth >= self.max_depth or len(sel) <= self.max_leaf:
                is_leaf[node] = True
                continue

            half = sz / 2.0
            octants = np.zeros(len(sel), dtype=np.int64)
            for d in range(3):
                octants |= (self.pos[sel, d] >= ctr[d]).astype(np.int64) << d

            for o in range(8):
                mask = octants == o
                csel = sel[mask]
                if csel.size == 0:
                    continue
                cctr = ctr.copy()
                for d in range(3):
                    cctr[d] += half if ((o >> d) & 1) else -half
                cidx = add_node(cctr, half, depth + 1, node)
                children[node][o] = cidx
                node_particles[cidx] = csel
                stack.append((csel, depth + 1, cctr, half, cidx))

        self.cell_center = np.asarray(centers, dtype=np.float32)
        self.cell_size = np.asarray(sizes, dtype=np.float64)
        self.cell_depth = np.asarray(depths, dtype=np.int64)
        self.cell_parent = np.asarray(parents, dtype=np.int64)
        self.cell_children = np.stack(children, axis=0)
        self.cell_is_leaf = np.asarray(is_leaf, dtype=bool)
        self._node_particles = node_particles

        leaf_of = np.empty(self.n, dtype=np.int64)
        for node, pids in node_particles.items():
            if self.cell_is_leaf[node]:
                leaf_of[pids] = node
        self.leaf_of = leaf_of

    # -- differentientiable moments (vectorised bottom-up) -----------------
    def moments(self, masses: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute every cell's monopole (mass), COM, and quadrupole bottom-up."""
        masses = masses.reshape(-1).float()
        device = masses.device
        K = len(self.cell_center)

        leaf_of = torch.from_numpy(self.leaf_of).to(device).long()
        pts = torch.from_numpy(self.pos).to(device).float()

        mass_sum = torch.zeros(K, device=device)
        mom1 = torch.zeros(K, 3, device=device)
        mom2 = torch.zeros(K, 3, 3, device=device)

        # Scatter leaf contributions.
        mass_sum = mass_sum.index_put_((leaf_of,), masses, accumulate=True)
        mom1 = mom1.index_put_((leaf_of,), masses.unsqueeze(1) * pts, accumulate=True)
        outer = pts.unsqueeze(2) * pts.unsqueeze(1)  # (N,3,3)
        mom2 = mom2.index_put_((leaf_of,), masses.unsqueeze(1).unsqueeze(1) * outer, accumulate=True)

        # Aggregate bottom-up by depth level (vectorised; max_depth iterations).
        depth = torch.from_numpy(self.cell_depth).to(device)
        parents = torch.from_numpy(self.cell_parent).to(device).long()
        max_depth = int(depth.max().item())
        for d in range(max_depth, 0, -1):
            nodes_d = torch.nonzero(depth == d, as_tuple=False).squeeze(1)
            if nodes_d.numel() == 0:
                continue
            p = parents[nodes_d]
            p = p[p >= 0]
            if p.numel() == 0:
                continue
            mass_sum = mass_sum.index_add_(0, p, mass_sum[nodes_d])
            mom1 = mom1.index_add_(0, p, mom1[nodes_d])
            mom2 = mom2.index_add_(0, p, mom2[nodes_d])

        total_mass = mass_sum
        com = mom1 / (total_mass.unsqueeze(1) + 1e-12)
        outer_m1 = mom1.unsqueeze(2) * mom1.unsqueeze(1)
        quadrupole = mom2 - outer_m1 / (total_mass.unsqueeze(1).unsqueeze(2) + 1e-12)

        return {"com": com, "total_mass": total_mass, "quadrupole": quadrupole}

    # -- sparse far-field interaction list --------------------------------
    def build_interaction_list(
        self,
        theta: float = 0.5,
        device: torch.device | None = None,
        max_interactions: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorised Barnes-Hut descent -> sparse ``(node, cell)`` far-field list.

        A cell contributes to a node's far field only if it satisfies the opening
        criterion ``size / dist < theta``. Near cells (including the node's own leaf
        cell) are *not* in the list -- they are handled by direct graph edges.

        Returns a tuple of index tensors ``(src, cell)`` with one entry per kept
        interaction. Memory is O(N log N) rather than O(N * K).
        """
        device = device or torch.device("cpu")
        cell_center = torch.from_numpy(self.cell_center).to(device).float()
        cell_size = torch.from_numpy(self.cell_size).to(device).float()
        children = torch.from_numpy(self.cell_children).to(device).long()
        is_leaf = torch.from_numpy(self.cell_is_leaf).to(device)
        pos = torch.from_numpy(self.pos).to(device).float()

        src = torch.arange(self.n, device=device)
        cell = torch.zeros(self.n, dtype=torch.long, device=device)  # root = 0

        out_src: list[torch.Tensor] = []
        out_cell: list[torch.Tensor] = []

        while src.numel() > 0:
            diff = pos[src] - cell_center[cell]  # (M,3)
            dist = diff.norm(dim=-1) + 1e-8  # (M,)
            opening = (cell_size[cell] / dist) < theta  # (M,)

            rec = opening
            if rec.any():
                out_src.append(src[rec])
                out_cell.append(cell[rec])

            expand = (~opening) & (~is_leaf[cell])
            e_src = src[expand]
            e_cell = cell[expand]
            if e_src.numel() == 0:
                break

            # Expand each surviving (node, cell) into its existing children.
            ch = children[e_cell]  # (E,8)
            src_x = e_src.unsqueeze(1).expand(-1, 8).reshape(-1)  # (E*8,)
            cell_x = ch.reshape(-1)
            keep = cell_x >= 0
            src = src_x[keep]
            cell = cell_x[keep]

            if max_interactions is not None and (len(out_src) == 0 or out_src[-1].numel() > max_interactions):
                # Safety cap: stop if the frontier explodes (pathological placement).
                break

        if out_src:
            interaction_src = torch.cat(out_src)
            interaction_cell = torch.cat(out_cell)
        else:
            interaction_src = torch.empty(0, dtype=torch.long, device=device)
            interaction_cell = torch.empty(0, dtype=torch.long, device=device)
        return interaction_src, interaction_cell


def multipole_moments_from_tree(
    tree: BarnesHutTree, masses: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Convenience wrapper around :meth:`BarnesHutTree.moments`."""
    return tree.moments(masses)


def exact_force(
    positions: torch.Tensor,
    masses: torch.Tensor,
    softening: float = 1e-4,
) -> torch.Tensor:
    """Exact pairwise gravitational acceleration (O(N^2)), for the error bound.

    ``a_i = G * sum_j m_j (x_j - x_i) / (|x_ij|^2 + s^2)^{3/2}``.
    """
    G = 1.0
    pos = positions
    diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # (N,N,3)
    dist_sq = (diff * diff).sum(-1) + softening**2
    inv_r3 = dist_sq.rsqrt() ** 3
    acc = torch.einsum("j,ij,ijI->iI", masses.float(), inv_r3, diff)
    return G * acc
