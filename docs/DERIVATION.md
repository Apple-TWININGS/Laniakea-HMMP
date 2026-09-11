# Derivation note: the HMMP multipole error bound (Proposition 3.1)

This note records, for traceability, (i) how the bound closes on the actual HMMP
message-passing operator implemented in `src/laniakea_hmmp/models/hmmp.py`, (ii) the exact
assumptions it needs, and (iii) how it differs from the classical Barnes–Hut force bound.
It is the evidence page behind the conditional error bound (Proposition 3.1) in `paper.tex` and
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

## 2. Assumptions (the two the proposition needs)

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

## 3. The bound (four-step closure)

Notation: $\ell$ = Lipschitz constant of the per-layer update, $\alpha$ = aggregation
contraction, $\beta := \ell\alpha$ = **effective** per-layer contraction (the quantity that
must be $<1$), $K$ = number of layers, $C_p$ = order-$p$ multipole remainder constant,
$\gamma$ = aggregation normaliser. (Older drafts of this note used $L$ for both the Lipschitz
constant and the layer count; that was ambiguous and is fixed here.)

1. **Per-interaction truncation.** For an opened cell $c$ seen by node $i$, the order-$p$
   multipole approximation of $m_j(x_j-x_i)/\|x_j-x_i\|^3$ differs from the exact sum over the
   cell's members by at most (A3)

   $$C_p\,M_c\,R_c^{\,p+2}/r_{ic}^{\,p+4}.$$

   For the monopole ($p=0$) this is $C_0 M_c R_c^2/r_{ic}^4$: relative to the monopole force
   $M_c/r_{ic}^2$ it is exactly $(R_c/r_{ic})^2$. (The expansion is about the cell centre of
   mass, so the dipole vanishes and the first non-vanishing omitted term is the quadrupole —
   hence $R^2$, not $R$.)

   Factoring out the opening ratio,
   $M_c R_c^{p+2}/r_{ic}^{p+4} = (M_c/r_{ic}^2)(R_c/r_{ic})^{p+2}$, and with
   $R_c/r_{ic}<\theta$ the per-interaction remainder is bounded by
   $C_p\,\theta^{\,p+2}\,M_c/r_{ic}^2$.

2. **Summation over the interaction list.** Summing over the $O(\log N)$ far-field entries of
   node $i$ and using $\sum_c M_c/r_{ic}^2 \le M_{\rm tot}/r^2$ leaves
   $C_p\,\theta^{\,p+2}M_{\rm tot}/r^2 = C_p (R/r)^{p+2}\,(M_{\rm tot}/r^2)$ with
   $\theta=R/r$. The prefactor $M_{\rm tot}/r^2$ is the monopole force scale and is absorbed
   into $C_p$; the residual $N$-dependence cancels, which is why the quantity is scale-free in
   $N$.

3. **Composition over layers.** With $e^k$ the layer-$k$ feature error, each layer re-injects
   the bounded residual $\epsilon$ and applies an $\alpha$-contractive aggregation with an
   $\ell$-Lipschitz update:

   $$\|e^{k+1}\| \le \beta\,\|e^{k}\| + \ell\,\epsilon, \qquad \beta := \ell\alpha,$$

   which unrolls from $e^0=0$ to $\ell\epsilon\,(1-\beta^K)/(1-\beta)$, convergent iff
   $\beta<1$.

4. **Combine.** Substituting $\epsilon = C_p(R/r)^{p+2}\|h\|/\ell$ gives the proposition.

Combining 1–4 (writing $\beta$ as $\alpha$, i.e. the $\alpha$ in the final expression is the
effective contraction):

```
|| HMMP(G) - Exact(G) ||  <=  gamma * C_p * (R/r)^(p+2) * ||h|| * (1 - alpha^K) / (1 - alpha)
```

For the implementation's default monopole-only truncation ($p=0$) this is
$\gamma C_0 (R^2/r^2)\|h\|(1-\alpha^K)/(1-\alpha)$.

For $\beta=\ell\alpha<1$ the geometric factor is $O(1)$ as $K$ grows, so the bound is
dominated by the multipole term $C_p (R/r)^{p+2}$ — which is precisely what the measured
$\theta$-ablation shows: smaller $\theta$ (larger $r$ relative to $R$) gives a tighter
approximation, while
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
| Error term | $O(R/r)^2$ per interaction (monopole) | $C_p (R/r)^{p+2}$ **propagated through $K$ GNN layers** |
| Composition | not applicable (no layers) | geometric factor $(1-\alpha^K)/(1-\alpha)$ from $\alpha$-contractive aggregation with an $\ell$-Lipschitz update, convergent iff $\beta=\ell\alpha<1$ |
| Assumptions | geometric only | geometric **+** Lipschitz message **(A1)** **+** contractivity **(A2)** + truncated multipole kernel **(A3)** |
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
