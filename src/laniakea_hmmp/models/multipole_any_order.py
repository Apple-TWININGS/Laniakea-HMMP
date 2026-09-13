"""Order-general truncated multipole far field, for the self-certifying surplus.

STATUS: WRITTEN BUT **NOT YET VERIFIED**. DO NOT USE AS A REFERENCE.
-------------------------------------------------------------------
``scripts/selfcertify_order_operator.py`` cross-checks this module against the shipped operator at
``l = 2`` on the same tree and the same interaction list, and that check currently FAILS:

    interaction lists        MATCH  (2406 far / 1544 near, both paths)
    force   rel deviation    2.27e-01        <- must be ~1e-7
    tidal   rel deviation    1.35e-02
    |a_near| = 1.312e2   |a_mine(l<=2)| = 2.92e-1   |a_ship| = |a_ref| = 1.507e2
    |T_near| = 1.497e3   |T_mine(l<=2)| = 1.15e-2   |T_ship| = |T_ref| = 1.496e3

The lists agree, so the fault is inside this module's near/far evaluation and not in the partition.
Something is wrong with the near-field and/or far-field assembly here -- note that ``|a_near|`` is
13% below ``|a_ship|`` while ``|T_near|`` is within 0.05% of ``|T_ship|``, which is not the
signature of a missing set of sources (that would depress both norms by the same factor) and
suggests an alignment/indexing error rather than a physics error. Until this is explained, the
order-refinement surplus on the real tree is NOT trustworthy; only the single-cell result in
``scripts/selfcertify_surplus.py`` is, and that one passes.

Why this exists at all
----------------------
``models/hmmp.py`` evaluates the far field at multipole order ``l <= 2`` only (``use_quadrupole``
is a boolean), so the hierarchical-surplus iterator -- which needs the SAME interaction list at two
orders, e.g. 0 and 2, or 2 and 4 -- cannot run on the shipped path. This module was written to
supply the missing far field for any even order, plus the exact near field.

What it computes
----------------
With d = x_query - com_cell, rel_b = x_b - com_cell and r = |d|, the Laplace expansion of the
potential is

    Phi(d) = sum_{l=0}^{L} r^{-(l+1)} sum_b m_b |rel_b|^l P_l(dhat . relhat_b)

which is exact for |rel_b| < r and is the same object ``paper.tex`` calls F_l. The acceleration and
the tidal tensor are obtained by differentiating that scalar with respect to d:

    a = grad_d Phi            (repo convention: a_i = sum_j m_j (x_j - x_i)/|x_j - x_i|^3)
    T = grad_d grad_d Phi

using ``torch.autograd`` rather than a hand-derived formula. That is deliberate: this repository has
already shipped one wrong hand-derived tidal term (defect D6) and one wrong hand-derived quadrupole
(D2), and the differentiated scalar cannot disagree with itself.

The far field is evaluated per interaction with the source cell expanded to its particles, so the
cost is O(sum_c n_c) per interaction rather than O(1). Making it O(1) per interaction requires
precomputing per-cell moments in a Cartesian multi-index basis plus the corresponding
kernel-derivative tensors, which is not done here.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import torch

__all__ = ["legendre_all", "far_field", "near_field", "complete_field"]


def legendre_all(x: torch.Tensor, l_max: int) -> list[torch.Tensor]:
    """P_0(x) .. P_lmax(x) by the three-term recurrence; differentiable in x."""
    out = [torch.ones_like(x)]
    if l_max == 0:
        return out
    out.append(x)
    for l in range(1, l_max):
        out.append(((2 * l + 1) * x * out[l] - l * out[l - 1]) / (l + 1))
    return out


def _cell_rows(tree, cells: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flat (owner, pid) expansion of arbitrary cells, NOT only leaves.

    ``BarnesHutTree.expand_leaf_particles`` covers leaves only (a non-leaf has zero leaf count),
    but admitted far cells are usually internal nodes, so this walks ``_node_particles`` instead.
    Unique cells are expanded once and shared, so the flat length is the sum over *distinct* cells.
    """
    cells = np.asarray(cells, dtype=np.int64)
    uniq, inv = np.unique(cells, return_inverse=True)      # inv has one entry per REQUEST
    counts = np.array([tree._node_particles[int(u)].size for u in uniq], dtype=np.int64)
    if uniq.size:
        pid = np.concatenate([tree._node_particles[int(u)] for u in uniq])
    else:
        pid = np.empty(0, dtype=np.int64)
    # rows are grouped by unique cell; map each row back to the request it belongs to
    cell_of_row = np.repeat(np.arange(uniq.size), counts)
    owner = inv[cell_of_row]
    return owner, pid


def far_field(tree, pos: torch.Tensor, mass: torch.Tensor, query: torch.Tensor,
              theta: float, l_max: int, com: torch.Tensor,
              far_src: torch.Tensor, far_cell: torch.Tensor,
              chunk_interactions: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    """Truncated far field at ``query`` nodes, order ``l_max``, on a caller-supplied list.

    ``far_src``/``far_cell`` are the (query-node, accepted-cell) pairs of
    ``BarnesHutTree.build_interaction_list``; passing them in is what lets two calls at different
    ``l_max`` see the *same* list, which is the whole point of the surplus.
    """
    dev = pos.device
    n_q = query.numel()
    s = far_src.to(dev).long()
    c = far_cell.to(dev).long()
    owner, pid = _cell_rows(tree, c.detach().cpu().numpy())
    owner_t = torch.from_numpy(owner).to(dev).long()
    pid_t = torch.from_numpy(pid).to(dev).long()

    qpos = pos[query.long()]                                  # (n_q,3)
    comd = com.to(dev).double()
    ccom = comd[c]                                            # (M,3)
    # far_src entries are GLOBAL particle indices; map them to their slot in the query set
    slot = torch.full((pos.shape[0],), -1, device=dev, dtype=torch.long)
    slot[query.long()] = torch.arange(n_q, device=dev)
    d = (pos[s].double() - ccom).detach().clone().requires_grad_(True)

    m_rows = mass.to(dev).double()[pid_t]                     # (R,)
    rel = pos[pid_t].double() - comd[c][owner_t]              # (R,3) central offsets
    ylen = torch.linalg.norm(rel, dim=1)
    safe = torch.clamp(ylen, min=1e-300)
    relhat = rel / safe[:, None]

    a_out = torch.zeros(n_q, 3, device=dev, dtype=torch.float64)
    T_out = torch.zeros(n_q, 3, 3, device=dev, dtype=torch.float64)

    M = int(s.numel())
    for b0 in range(0, M, chunk_interactions):
        b1 = min(M, b0 + chunk_interactions)
        idx = torch.nonzero((owner_t >= b0) & (owner_t < b1), as_tuple=False).squeeze(1)
        if idx.numel() == 0:
            continue
        d_b = d[b0:b1]
        o = owner_t[idx] - b0
        d_row = d_b[o]
        r = torch.linalg.norm(d_row, dim=1)
        dhat = d_row / r[:, None]
        cosg = torch.clamp((relhat[idx] * dhat).sum(1), -1.0, 1.0)
        P = legendre_all(cosg, l_max)
        phi = torch.zeros(d_b.shape[0], dtype=torch.float64, device=dev)
        for l in range(l_max + 1):
            phi = phi.index_add(0, o, m_rows[idx] * (safe[idx] ** l) * P[l] / r ** (l + 1))
        (g,) = torch.autograd.grad(phi.sum(), d_b, create_graph=True)
        cols = []
        for k in range(3):
            (gk,) = torch.autograd.grad(g[:, k].sum(), d_b, retain_graph=True)
            cols.append(gk)
        a_out.index_add_(0, slot[s[b0:b1]], g.detach())
        T_out.index_add_(0, slot[s[b0:b1]], torch.stack(cols, dim=1).detach())
    return a_out, T_out


def near_field(tree, pos: torch.Tensor, mass: torch.Tensor, query: torch.Tensor,
               near_src: torch.Tensor, near_cell: torch.Tensor,
               softening: float = 0.0, chunk: int = 2_000_000
               ) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact direct sums over the non-admitted near leaves. Order independent by construction."""
    dev = pos.device
    n_q = query.numel()
    ns = near_src.detach().cpu().numpy()
    nc = near_cell.detach().cpu().numpy()
    a_out = torch.zeros(n_q, 3, device=dev, dtype=torch.float64)
    T_out = torch.zeros(n_q, 3, 3, device=dev, dtype=torch.float64)
    if ns.size == 0:
        return a_out, T_out
    owner, pid, mask = tree.expand_leaf_particles(nc, self_particles=ns)
    # The mask excludes the query particle from its own leaf; dropping it injects a self-term of
    # magnitude ~1/eps^2 and swamps everything (measured: 1e13 on a 1e0 field). The shipped
    # operator applies it, so this must too or the cross-check is meaningless.
    owner, pid = owner[mask], pid[mask]
    owner_t = torch.from_numpy(owner).to(dev).long()
    pid_t = torch.from_numpy(pid).to(dev).long()
    # near_src entries are GLOBAL particle indices; map them to their slot in the query set
    slot = torch.full((pos.shape[0],), -1, device=dev, dtype=torch.long)
    slot[query.long()] = torch.arange(query.numel(), device=dev)
    m = mass.to(dev).double()[pid_t]
    src = pos[pid_t].double()
    eps2 = float(softening) ** 2
    for b0 in range(0, owner_t.numel(), chunk):
        b1 = min(owner_t.numel(), b0 + chunk)
        o = owner_t[b0:b1]
        dest = torch.from_numpy(ns[o]).to(dev).long()
        dd = src[b0:b1] - pos[dest].double()
        r2 = (dd * dd).sum(1) + eps2
        inv3 = r2 ** -1.5
        inv5 = inv3 / r2
        mb = m[b0:b1]
        a_out.index_add_(0, slot[dest], mb[:, None] * dd * inv3[:, None])
        Tb = mb[:, None, None] * (3.0 * (dd[:, :, None] * dd[:, None, :]) * inv5[:, None, None]
                                  - torch.eye(3, device=dev, dtype=torch.float64)
                                  * inv3[:, None, None])
        T_out.index_add_(0, slot[dest], Tb)
    return a_out, T_out


def complete_field(tree, pos: torch.Tensor, mass: torch.Tensor, query: torch.Tensor,
                   theta: float, l_max: int, moments: dict, opening_mode: str = "com",
                   softening: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Complete operator = exact near leaves + order-``l_max`` far field, at one theta."""
    fs, fc, ns, nc = tree.build_interaction_list(
        theta=theta, device=pos.device, query_nodes=query, opening_mode=opening_mode,
        com=moments["com"])
    a_f, T_f = far_field(tree, pos.double(), mass.double(), query, theta, l_max,
                         moments["com"].double(), fs, fc)
    a_n, T_n = near_field(tree, pos.double(), mass.double(), query, ns, nc, softening)
    return a_f + a_n, T_f + T_n
