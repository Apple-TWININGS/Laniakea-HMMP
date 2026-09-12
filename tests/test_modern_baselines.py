"""Correctness tests for the ported 2024 baselines.

These are not shape smoke tests. Each test re-derives the *mechanism* the cited
paper defines, by the most direct (and most expensive) route available, and
checks the ported implementation reproduces it. If the port silently drifts from
the published block -- wrong head bookkeeping, wrong token indexing, wrong
softmax grouping -- these fail.
"""

from __future__ import annotations

import torch

from laniakea_hmmp.models.modern_baselines import (
    PolyFormerReg,
    PolynormerReg,
    _GATLocal,
    _GlobalAttn,
    _segment_softmax,
    _sym_norm_edges,
)


def _ring_graph(n: int, k: int = 4) -> torch.Tensor:
    src = torch.arange(n).repeat(k)
    dst = (torch.arange(n).repeat(k) + torch.arange(k).repeat_interleave(n) + 1) % n
    return torch.stack([src, dst])


# ---------------------------------------------------------------------------
# PolyFormer: the monomial polynomial basis
# ---------------------------------------------------------------------------


def test_polyformer_basis_matches_explicit_monomial_propagation():
    """[x, Ax, ..., A^K x] with A = gcn_norm(A + I), built densely."""
    torch.manual_seed(0)
    n, d, k = 60, 3, 4
    ei = _ring_graph(n)
    x = torch.rand(n, d)

    src, dst, w = _sym_norm_edges(ei, n, x.dtype)
    a_dense = torch.zeros(n, n, dtype=x.dtype)
    a_dense[dst, src] = w  # edge j->i contributes A[i, j]

    model = PolyFormerReg(node_dim=d, hidden_dim=8, n_layers=1, K=k)
    basis = model._basis(x, ei)
    assert basis.shape == (k + 1, n, d)

    reference = [x]
    for _ in range(k):
        reference.append(a_dense @ reference[-1])
    reference = torch.stack(reference, dim=0)
    assert torch.allclose(basis, reference, atol=1e-5), (
        basis - reference
    ).abs().max().item()


def test_polyformer_basis_is_stochastic_for_the_constant_field():
    """A = D^-1/2 (A+I) D^-1/2 has row sums <= 1, so a constant field must not blow up.

    This is the property that makes the monomial basis usable as tokens; a basis
    built from an unnormalised adjacency would grow like k^K per hop and make the
    token attention numerically useless at K=8.
    """
    torch.manual_seed(0)
    n, k = 200, 8
    ei = _ring_graph(n)
    x = torch.ones(n, 1)
    model = PolyFormerReg(node_dim=1, hidden_dim=8, n_layers=1, K=k)
    basis = model._basis(x, ei)
    norms = basis.abs().amax(dim=(1, 2))
    assert torch.all(norms <= 1.0 + 1e-5), norms
    assert torch.all(basis > 0)


def test_polyformer_no_parameter_in_the_basis():
    """The basis must depend on data only -- that is what makes it cheap at 2.3M."""
    model = PolyFormerReg(node_dim=2, hidden_dim=16, n_layers=2, K=3)
    names = [n for n, _ in model.named_parameters()]
    assert not any("basis" in n for n in names)


# ---------------------------------------------------------------------------
# Polynormer: the linear global attention
# ---------------------------------------------------------------------------


def test_polynormer_global_attention_matches_dense_kernel_attention():
    """The einsum form must equal the explicit O(N^2) kernel-trick attention."""
    torch.manual_seed(1)
    n, hidden, heads, layers = 40, 6, 2, 2
    width = heads * hidden
    attn = _GlobalAttn(hidden, heads, layers, dropout=0.0)
    attn.eval()
    x = torch.randn(n, width)

    got = attn(x)

    # Brute-force re-derivation of the same recurrence, with the N x N
    # compatibility matrix formed explicitly instead of factorised.
    ref = x
    with torch.no_grad():
        for i in range(layers):
            h = attn.h_lins[i](ref)
            k = torch.sigmoid(attn.k_lins[i](ref)).view(n, hidden, heads)
            q = k
            v = attn.v_lins[i](ref).view(n, hidden, heads)
            # [N, N, heads] compatibility <q_i, k_j>
            compat = torch.einsum("idh,jdh->ijh", q, k)
            den = compat.sum(dim=1, keepdim=True)  # [N,1,heads]
            weights = compat / den
            num = torch.einsum("ijh,jdh->idh", weights, v)
            ref = attn.lns[i](num.reshape(n, -1)) * h
            ref = torch.relu(attn.lin_out(ref))
    assert torch.allclose(got, ref, atol=1e-5), (got - ref).abs().max().item()


def test_polynormer_global_attention_is_permutation_equivariant():
    """Global attention has no positional term, so node order must not matter."""
    torch.manual_seed(2)
    n, hidden, heads = 32, 8, 2
    attn = _GlobalAttn(hidden, heads, 1, dropout=0.0)
    attn.eval()
    x = torch.randn(n, heads * hidden)
    perm = torch.randperm(n)
    with torch.no_grad():
        a = attn(x)[perm]
        b = attn(x[perm])
    assert torch.allclose(a, b, atol=1e-5)


# ---------------------------------------------------------------------------
# the local attention layer
# ---------------------------------------------------------------------------


def test_gat_local_matches_explicit_per_head_softmax():
    torch.manual_seed(3)
    n, in_dim, out_dim, heads = 50, 7, 5, 3
    ei = _ring_graph(n)
    layer = _GATLocal(in_dim, out_dim, heads)
    x = torch.randn(n, in_dim)
    got = layer(x, ei)

    src, dst = ei[0], ei[1]
    with torch.no_grad():
        wh = layer.W(x).view(n, heads, out_dim)
        ref = torch.zeros(n, heads, out_dim)
        for h in range(heads):
            e = (wh[:, h, :] * layer.att_src[h]).sum(-1)[src] + (
                wh[:, h, :] * layer.att_dst[h]
            ).sum(-1)[dst]
            e = torch.nn.functional.leaky_relu(e, 0.2)
            for node in range(n):
                mask = dst == node
                if not mask.any():
                    continue
                alpha = torch.softmax(e[mask], dim=0)
                ref[node, h] = (alpha.unsqueeze(-1) * wh[src[mask], h, :]).sum(0)
        ref = ref.view(n, heads * out_dim)
    assert torch.allclose(got, ref, atol=1e-5), (got - ref).abs().max().item()


def test_segment_softmax_normalises_per_destination():
    scores = torch.tensor([[1.0], [2.0], [3.0], [0.5]])
    dst = torch.tensor([0, 0, 1, 1])
    out = _segment_softmax(scores, dst, 2)
    assert torch.allclose(out[:2].sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.allclose(out[2:].sum(), torch.tensor(1.0), atol=1e-6)
    # Within a group the ordering must be preserved.
    assert out[1] > out[0] and out[2] > out[3]


# ---------------------------------------------------------------------------
# end-to-end contract
# ---------------------------------------------------------------------------


def test_both_models_satisfy_the_baseline_contract_and_train():
    torch.manual_seed(4)
    n = 300
    pos = torch.rand(n, 3)
    mass = torch.rand(n)
    x = torch.rand(n, 2)
    ei = _ring_graph(n)
    center = pos.mean(0)
    size = float((pos.max(0).values - pos.min(0).values).max())

    for cls in (PolyFormerReg, PolynormerReg):
        model = cls(node_dim=2, hidden_dim=16, n_layers=2, edge_chunk=100,
                    use_checkpoint=True)
        model.train()
        out = model(pos, mass, x, ei, center, size)
        assert out.shape == (n,)
        loss = out.pow(2).mean()
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        # Every parameter must receive signal -- a port that silently detaches a
        # branch (e.g. the polynomial tokens) would still produce a finite loss.
        assert all(g.abs().sum() > 0 for g in grads)

        model.eval()
        with torch.no_grad():
            out_eval = model(pos, mass, x, ei, center, size)
        assert out_eval.shape == (n,)
        assert torch.isfinite(out_eval).all()


def test_chunking_does_not_change_the_result():
    """The chunk size is a memory knob; it must not change the maths."""
    torch.manual_seed(5)
    n = 250
    pos = torch.rand(n, 3)
    mass = torch.rand(n)
    x = torch.rand(n, 2)
    ei = _ring_graph(n)
    center = pos.mean(0)
    size = float((pos.max(0).values - pos.min(0).values).max())

    for cls in (PolyFormerReg, PolynormerReg):
        a = cls(node_dim=2, hidden_dim=16, n_layers=2, edge_chunk=n)
        b = cls(node_dim=2, hidden_dim=16, n_layers=2, edge_chunk=64)
        b.load_state_dict(a.state_dict())
        a.eval()
        b.eval()
        with torch.no_grad():
            oa = a(pos, mass, x, ei, center, size)
            ob = b(pos, mass, x, ei, center, size)
        assert torch.allclose(oa, ob, atol=1e-6), (oa - ob).abs().max().item()


def test_checkpointing_matches_the_plain_forward():
    """Gradient checkpointing must be numerically transparent."""
    torch.manual_seed(6)
    n = 200
    pos = torch.rand(n, 3)
    mass = torch.rand(n)
    x = torch.rand(n, 2)
    ei = _ring_graph(n)
    center = pos.mean(0)
    size = float((pos.max(0).values - pos.min(0).values).max())

    # Dropout is disabled because it draws a fresh mask on every forward pass:
    # two instances would then differ by the mask, not by checkpointing, and the
    # test could not see the thing it is meant to check. Checkpointing itself is
    # only active in training mode, so train() stays on.
    nodrop = dict(dropout=0.0, in_dropout=0.0, global_dropout=0.0, dprate=0.0)

    for cls in (PolyFormerReg, PolynormerReg):
        a = cls(node_dim=2, hidden_dim=16, n_layers=2, edge_chunk=100,
                use_checkpoint=True, **nodrop)
        b = cls(node_dim=2, hidden_dim=16, n_layers=2, edge_chunk=100,
                use_checkpoint=False, **nodrop)
        b.load_state_dict(a.state_dict())
        a.train()
        b.train()
        loss_a = a(pos, mass, x, ei, center, size).pow(2).mean()
        loss_b = b(pos, mass, x, ei, center, size).pow(2).mean()
        assert torch.allclose(loss_a, loss_b, atol=1e-6)
        loss_a.backward()
        loss_b.backward()
        for pa, pb in zip(a.parameters(), b.parameters()):
            if pa.grad is None:
                assert pb.grad is None
                continue
            assert torch.allclose(pa.grad, pb.grad, atol=1e-5)
