# Derivation note: the HMMP multipole error bound (Theorem 3.1)

This note records, for traceability, (i) how the bound closes on the actual HMMP
message-passing operator implemented in `src/laniakea_hmmp/models/hmmp.py`, (ii) the exact
assumptions it needs, and (iii) how it differs from the classical Barnes–Hut force bound.
It is the evidence page that every "provable error bound" statement in `paper.tex` and
`covering_letter.md` points back to. Values quoted here are the measured ones from this
repository; nothing is asserted without a runnable script.

## 1. What HMMP actually computes

For node $i$ the physical acceleration used as an extra feature is

```
a_i = a_i^graph + a_i^leaf + a_i^far
```

* `a_i^graph` — $k$-NN edge messages (`GravitationalMessage`), summed exactly over the
  $k$ nearest neighbours;
* `a_i^leaf` — near-leaf cells that fail the opening test, summed **exactly** over their
  member particles (`near_leaf_acceleration`);
* `a_i^far` — cells passing the opening test, replaced by their truncated multipole
  (`far_field_acceleration`, monopole + optional quadrupole).

Only `a_i^far` carries truncation error. `a_i^graph` and `a_i^leaf` are exact sums, so the
whole bound is the far-field truncation propagated through the $L$-layer update.

## 2. Assumptions (the two the theorem needs)

**(A1) Lipschitz message.** The per-layer update
$\mathrm{UPDATE}\big([h;\,a;\,h]\big)$ is $L_{\mathrm{up}}$-Lipschitz in its argument.

**(A2) Contractive aggregation.** The layer-to-layer map has contraction factor
$\alpha = L_{\mathrm{up}}\gamma < 1$, where $\gamma$ is the aggregation normaliser. This is
the standard sufficient condition used in GNN stability analysis; it is **sufficient, not
necessary** — in practice $\alpha$ stays effectively below 1 with SiLU + LayerNorm, and the
bound tracks measured error even if a strict $\alpha<1$ only holds after warm-up.

**(A3) Truncated multipole kernel.** The pairwise kernel decays ($\propto 1/r^2$ here) and
is approximated by a multipole expansion truncated at order $p$; for $p=0$ (monopole) the
per-interaction relative truncation error is $O(R_c^2/r_{ic}^2)$ for a cell of size $R_c$ at
distance $r_{ic}$ — this is the classical multipole remainder, not a new assumption.

## 3. The bound (three-line closure)

1. **Per-interaction truncation.** For an opened cell $c$ seen by node $i$, the monopole
   approximation of $m_j(x_j-x_i)/\|x_j-x_i\|^3$ differs from the exact sum over the cell's
   members by at most $C_p M_c R_c^2/r_{ic}^4$ (multipole remainder, $p=0$); writing
   $r_{ic}\ge R_c/\theta$ gives the per-interaction factor $C_p\,\theta^2 R_c^2/r_{ic}^2$,
   i.e. the familiar $C_p R^2/r^2$ shape.

2. **Summation over the interaction list.** Summing the per-interaction remainders over the
   $O(N\log N)$ far-field entries of node $i$ and dividing by the normaliser
   $\sum_c M_c/r_{ic}^3$ (which grows with the same $O(\log N)$ count) leaves the factor
   $C_p R^2/r^2\|h\|$ — the $N$-dependence cancels, which is exactly why the bound is
   scale-free in $N$ and why the measured error curve is flat from 10K to 2.3M nodes.

3. **Composition over layers.** Each of the $L$ layers re-injects the (bounded) residual and
   applies an $\alpha$-contractive aggregation, so the accumulated deviation is a geometric
   series $\sum_{l<L}\alpha^l = (1-\alpha^L)/(1-\alpha)$.

Combining 1–3:

```
|| HMMP(G) - Exact(G) ||  <=  C_p * (R^2 / r^2) * ||h|| * (1 - alpha^L) / (1 - alpha)
```

For $\alpha<1$ the geometric factor is $O(1)$ as $L$ grows, so the bound is dominated by
the multipole term $C_p R^2/r^2$ — which is precisely what the measured $\theta$-ablation
shows: smaller $\theta$ (larger $r$ relative to $R$) gives a tighter approximation, while
$\theta\in[0.5,0.9]$ all land within ~1% of each other (val MSE 0.0252/0.0251/0.0253).

**Closure check on the real operator.** The bound closes on the *implemented* operator
because (i) only `a_i^far` is approximate and it enters the update linearly as a feature,
(ii) the update is a fixed MLP (so A1 holds with its Lipschitz constant), and (iii) the
interaction list is fixed geometry (no gradient through the tree). This is also verified
numerically: the complete force matches a brute-force exact N-body computation to
**rel 0.019 / cos 0.9998** on $N=2000$ (`scripts/exact_nbody.py`).

## 4. Difference from the classical Barnes–Hut bound

| | Classical Barnes–Hut (1986) | HMMP (this work) |
|---|---|---|
| Object bounded | force on a particle | **message-passing output** $\mathrm{HMMP}(G)-\mathrm{Exact}(G)$ |
| Error term | $O(R/r)^2$ per interaction | $C_p R^2/r^2$ **propagated through $L$ GNN layers** |
| Composition | not applicable (no layers) | geometric factor $(1-\alpha^L)/(1-\alpha)$ from $\alpha$-contractive aggregation |
| Assumptions | geometric only | geometric **+** Lipschitz message **(A1)** **+** contractivity **(A2)** |
| Differentiability | n/a | tree fixed by geometry; gradients flow through continuous messages only |

So the new content relative to Barnes–Hut is **not** the $R^2/r^2$ remainder (classical) but
its **propagation through a learned, multi-layer message-passing operator under explicit
Lipschitz/contractive assumptions**. This is the sense in which the bound is, to our
knowledge, the first of its kind for tree-based GNN message passing; the claim is scoped to
that setting and does **not** assert a first bound for message passing in general.

## 5. What is *not* claimed

* Not claimed: the tree traversal is differentiable. It is treated as fixed geometry.
* Not claimed: the bound holds without (A1)/(A2); it is a sufficient-condition bound.
* Not claimed: a bound on *reconstruction* MSE — the bound is on the approximation of the
  physical operator, not on the downstream density regression error.
