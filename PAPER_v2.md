# Differentiable Barnes–Hut: A Hierarchical Multipole Operator with a Verified Truncation Bound, at 2.3M Particles

**Anonymous Authors**
**Target Venue: ICML 2027, AI4Science Track**

> **Reproducibility note.** Every number below is produced by a script in this repository and is
> traceable to a committed artifact; `docs/PROVENANCE.md` maps each one to its source, and the
> code state is tagged **`v1.0-paper`**.
>
> **Scope.** This version is deliberately restricted to the **operator and its error**. An
> earlier version also reported a downstream **density-reconstruction** application (per-particle
> log-density regression with graph baselines, power-spectrum errors, paired tests). **That entire
> application has been withdrawn.** It rested on node features whose first component was
> **bit-identical to the regression target** and whose second was a **global constant**, so every
> model in that comparison sat near the predict-the-mean floor and the differences between models
> measured almost nothing. The defect is recorded in §D1 below (and in Appendix
> `app:provenance` of `paper.tex`). No result in this document depends on it: the operator
> experiments take **only positions and masses** as input and use the brute-force $O(N^2)$ sum
> itself as ground truth.
>
> Earlier-draft claims that could not be reproduced (DESI observational analysis, weak-lensing
> filament detection, persistent-homology / bottleneck-distance topology claims, and N-body
> reference numbers) had already been removed rather than reported as fact.

---

### Abstract

Cosmological N-body simulation needs pairwise gravity without $O(N^2)$ cost, and a surrogate for
it needs a stated error, not merely a small one. We present **Laniakea-HMMP**, a differentiable
Barnes–Hut operator that replaces neighbour aggregation with an explicit near/far decomposition
— exact near-leaf sums plus a truncated multipole far field over an octree, with the interaction
list cached across epochs — and we give a remainder bound on the far-field truncation
(Proposition 3.1). The bound's *order* dependence is verified directly rather than asserted: the
ratio between consecutive multipole orders times the opening angle is constant at
**$1.171843 \pm 0.064655$ over 21 settings**, a scatter of **5.5174%**. The complete operator
matches a brute-force exact N-body force to global relative error **0.019235** with direction
cosine **0.999815**, and it runs at **2.3M particles** within $O(N\log N)$ memory. We also report
precisely where the Barnes–Hut opening criterion stops being valid.

---

### 1. Introduction

#### 1.1 The problem

Simulating gravitational dynamics at cosmological scale is an exascale N-body problem: the
pairwise force sum is $O(N^2)$, and at $N \sim 10^6$–$10^7$ particles that sum dominates the cost
of every time step. The Barnes–Hut tree [Barnes & Hut, 1986] and the fast multipole method
[Greengard & Rokhlin, 1987] solve the cost problem by replacing distant pairwise interactions with
a truncated multipole expansion. They are the workhorses of production cosmology codes, but they
are written as hand-tuned numerical kernels, they are not differentiable, and the error they
incur is controlled by a heuristic opening angle rather than by a stated remainder.

That gap matters as learned surrogates for simulation enter the picture. A model that consumes a
force field inherits whatever error the field carries, so the operator underneath a surrogate
needs to come with an error one can reason about — not merely a number that looks small in one
benchmark.

#### 1.2 Our approach

HMMP re-expresses the Barnes–Hut operator so that it is differentiable end-to-end and accompanied
by a remainder bound on its far-field truncation (Proposition 3.1). Every interaction is split
into an exact near field (leaf direct sums) and a truncated multipole far field; the resulting
interaction list is cached across epochs; and the tree geometry — which is not differentiable and
does not need to be — is kept separate from the multipole moments, which are computed with
differentiable tensor operations.

**The bound's structure, not merely its existence, is what we test.** Proposition 3.1 predicts
that raising the multipole order by one multiplies the truncation error by $R/r$, and because a
cell is admitted only when $R/r < \theta$, the ratio of consecutive-order errors must be
proportional to $1/\theta$. We verify exactly that: over $21$ $(N,\theta)$ settings the product
$\mathrm{ratio} \times \theta$ is **$1.171843 \pm 0.064655$**, constant to **5.5174%** (§4.2). We
verify the operator itself against brute-force exact N-body forces (§4.1), and we report the
regime in which the centre-of-mass opening criterion fails, at $\theta = 0.70$ (§5).

Reaching the largest scale is a *consequence* of the operator rather than the claim: at $2.3$M
particles the interaction-list memory grows as $O(N\log N)$ and fits on one 80 GB device (§4.3).

**Scope.** We deliberately restrict this paper to the operator and its error. We make no
downstream reconstruction claim: the contribution is a differentiable multipole operator with a
verified bound and a measured cost profile, and the experiments that follow are force-accuracy and
cost experiments.

#### 1.3 Contributions

1. **Operator.** A differentiable Barnes–Hut multipole operator with an explicit near/far split
   (exact near-leaf sums + truncated multipole far field), a cached interaction list, and
   $O(N\log N)$ memory — measured to $2.3$M particles on a single 80 GB GPU.
2. **Bound.** A remainder bound on the far-field truncation (Proposition 3.1), under stated
   Lipschitz / contractivity assumptions, with the multipole remainder **derived** rather than
   asserted (Appendix B) and an explicit $C_p \lesssim (2p+5)/(1-\theta)$.
3. **Verification.** A direct test of the bound's *order* dependence — $\mathrm{ratio}\times\theta
   = 1.171843 \pm 0.064655$ over $21$ settings — and a direct test of the operator against a
   brute-force exact N-body force (global relative error $0.019235$, direction cosine $0.999815$).
4. **A stated breakdown.** The regime in which the centre-of-mass opening criterion becomes
   invalid ($\theta = 0.70$), where raising the multipole order makes the error *worse*.

---

### 2. Related Work

- **Deep learning for cosmology.** Machine learning has been applied to cosmological parameter
  inference [Ntampaka et al., 2019] and to generative modelling of cosmological fields
  [Lanusse et al., 2021]; neural surrogates that accelerate N-body simulation [He et al., 2019]
  typically operate on gridded density fields rather than particle-based graphs.
- **Closest work.** Kvasiuk et al. [2024] reconstruct a continuous cosmological field from
  discrete tracers with a GNN at galaxy scale ($\sim 10^3$–$10^4$ nodes) and dense pairwise
  attention. Such surrogates consume a force or density field; we work one level down, on the
  *interaction operator* that produces it — an explicit near/far split whose far field is a
  truncated multipole expansion, which is what makes $O(N\log N)$ possible and what
  Proposition 3.1 bounds.
- **Scalable GNNs and physics-informed architectures.** Sampling [Hamilton et al., 2017],
  neighbourhood approximation [Chen et al., 2018] and hierarchical pooling [Ying et al., 2018]
  scale GNNs; HMMP is closest to physics-inspired acceleration structures [Barnes & Hut, 1986;
  Greengard & Rokhlin, 1987], adapted here for differentiable use. Interaction networks
  [Battaglia et al., 2016], equivariant GNNs [Satorras et al., 2021] and learned mesh simulators
  [Pfaff et al., 2021] embed physical structure into the message function, while Hamiltonian
  [Greydanus et al., 2019] and Lagrangian [Sanchez-Gonzalez et al., 2020] GNNs embed symmetries
  explicitly; our gravitational kernel encodes the inverse-square law as an inductive bias at
  million-particle scale, within the broader geometric-deep-learning programme [Bronstein et al.,
  2021].

---

### 3. Method

#### 3.1 Operator under test and benchmark protocol

The object we study approximates the exact pairwise Newtonian acceleration

$$a_i^{\mathrm{exact}} = \sum_{j \neq i} m_j \, \frac{x_j - x_i}{\left(\|x_j - x_i\|^2 + \epsilon^2\right)^{3/2}},$$

evaluated on the $2.3$M dark-matter particles of a real CAMELS $L25n256$ snapshot (box
$25$ Mpc/$h$, $z \approx 6$) [Villaescusa-Navarro et al., 2023], softened with
$\epsilon = 10^{-4}$. **Ground truth is the brute-force $O(N^2)$ sum itself.** We use no simulated
or learned target, so every accuracy number in this paper is a statement about the operator and
nothing else.

**Metrics.** We report the *global* relative force error
$\|\hat a - a^{\mathrm{exact}}\| / \|a^{\mathrm{exact}}\|$ and the direction cosine between the
flattened fields, which separates a magnitude error from a direction error, together with the
per-particle relative-error mean where it is needed to characterise a tail. All of them are
measured on the *complete* operator — near-leaf exact sums *plus* the truncated far field — and
never on the far field alone, which omits the near contribution and would under-report the error.
Where a far-field-only number appears it is labelled explicitly, because the two are not
interchangeable.

#### 3.2 Hierarchical Multipole Message Passing

**Barnes–Hut tree.** Following a vectorised bottom-up octree construction, each cell $c$ holds its
centre of mass $r_c$ and total mass $M_c$. For a cell of size $R$ and a particle at distance $r$,
the cell is *opened* (split) iff $R/r < \theta$; otherwise it is a far cell. This yields a sparse
interaction list $\{(i,c)\}$ (far cell per node). A second list carries near-leaf cells whose
particles are summed exactly.

**Far-field message.** For far cell $c$ the monopole contribution to node $i$ is

$$a_i^{\mathrm{far}} = \sum_{c} \frac{M_c\,(r_c - x_i)}{\|r_c - x_i\|^3},$$

computed in bounded batches over the interaction list; an optional quadrupole term refines it. The
near field uses exact leaf direct sums.

**Composition of the operator.** The physical field HMMP returns is a sum of three terms,
$a_i^{\mathrm{phys}} = a_i^{\mathrm{graph}} + a_i^{\mathrm{leaf}} + a_i^{\mathrm{far}}$, of which
the first two — a $k$-NN edge sum and the exact near-leaf direct sums — are computed exactly, so
that *only* $a_i^{\mathrm{far}}$ carries truncation error. This is the decomposition
Proposition 3.1 bounds. When HMMP is used as a surrogate rather than as a solver, the field is
injected into a node update $h_i^{l+1} = \mathrm{UPDATE}([h_i^l; a_i^{\mathrm{phys}}])$ with a
small MLP $\mathrm{UPDATE}$; the operator itself is untouched by that, and **no result in this
paper depends on it**. The octree and its interaction list are cached across evaluations, so
repeated calls on a fixed particle set rebuild neither; memory is $O(N\log N)$, not $O(N^2)$.

**Complexity.** Octree construction $O(N\log N)$; forward $O(N\log N)$ per layer; memory
$O(N\log N)$.

#### 3.3 Error bound: Proposition 3.1

**Proposition 3.1 (restricted to the regime the implementation uses).** Consider a pairwise kernel
$k(x_i, x_j) = m_j (x_j - x_i)/\|x_j - x_i\|^3$ approximated by a multipole expansion of order $p$
($p = 0$ = monopole only, the default throughout this paper; $p = 1$ adds the quadrupole and
enters only the order-validation study of §4.2). Let the per-layer update be $\ell$-Lipschitz in
its argument, and let the aggregation be $\alpha$-contractive, so that the *effective* per-layer
contraction is $\beta := \ell\alpha < 1$ (the condition under which the geometric series
converges), and let the network have $K$ layers. Then

$$\left\|\mathrm{HMMP}(G) - \mathrm{Exact}(G)\right\| \le \gamma\, C_p \left(\frac{R}{r}\right)^{p+2} \|h\| \, \frac{1 - \beta^{K}}{1 - \beta},$$

where $R$ is the cell size, $r$ the interaction distance (a cell is opened iff $R/r < \theta$),
$C_p$ the multipole remainder constant of order $p$, $\gamma$ the aggregation normaliser, $\beta$
the effective per-layer contraction and $K$ the number of layers.

**Symbols and scope.** The bound carries $\beta = \ell\alpha$, the *effective* per-layer
contraction — not the bare aggregation contraction $\alpha$; only $\beta < 1$ makes the geometric
series converge. There are exactly four constants: $\ell$ and $\alpha$ (from the network), $C_p$
(from the multipole remainder) and $\gamma$ (the normaliser). It covers *far-field multipole
truncation only*: the near-leaf sums and the $k$-NN edge sums are computed exactly and contribute
no truncation error, so it bounds the physical operator $a^{\mathrm{phys}}$, *not* any downstream
learned objective. With the default of monopole only ($p = 0$), $(R/r)^{p+2} = (R/r)^2$ — the
quadrupole term the monopole drops — which is the familiar $R^2/r^2$ shape.

**The remainder A3 is derived, not asserted.** For a cell of size $R_c$ at distance
$r_{ic} > R_c/\theta$, the order-$p$ multipole approximation satisfies

$$\left\|\hat a_{c \to i}^{(p)} - a_{c \to i}^{\mathrm{exact}}\right\| \le C_p \, M_c \, \frac{R_c^{\,p+2}}{r_{ic}^{\,p+4}},$$

with an explicit $C_p \lesssim (2p+5)/(1-\theta)$. The expansion is taken about the cell
**centre of mass**, so the *dipole* moment vanishes identically and the first non-vanishing
omitted term is the quadrupole — which is why the monopole's leading remainder carries $R^2$ and
not $R$. This index shift is the step that is easy to get wrong, and an earlier draft simply
asserted it; Appendix B now derives it explicitly (Step A: which potential term is omitted;
Step B: potential → force).

**What is verified, and what is not.** The constants are *not* fitted to the measurements. **Both
structural predictions are verified directly** (§4.2 and §4.3): the force error falls as the
opening angle tightens, and the ratio between consecutive multipole orders is proportional to
$1/\theta$, with the proportionality constant stable to $5.5\%$ across $21$ $(N,\theta)$ settings.
What remains *unverified* is the layer-count factor $(1-\beta^{K})/(1-\beta)$ and the absolute
value of $C_p$, which we cannot compute for a learned kernel; we therefore report **no
quantitative bound-versus-measurement ratio**. Note in particular that $C_p$ now silently contains
a mass-distribution- and geometry-dependent factor (the monopole force scale $M_{\rm tot}/r^2$ is
absorbed into it), so it is a symbol for a constant of the mass distribution and the tree, not a
computable number. We also do not prove that the *trained* network satisfies the
effective-contractivity hypothesis $\beta < 1$; it is a sufficient condition we support
empirically, not a certified property of the learned weights.

**Novelty, scoped.** Hierarchical approximation error analysis is mature in the FMM, Barnes–Hut
and $\mathcal{H}$-matrix literature. What we claim is narrower: an explicit remainder bound for a
*differentiable* message-passing operator whose far field is a truncated multipole kernel. The
layer-wise propagation of the truncation error, and hence the origin of the $(1-\beta^{K})/(1-\beta)$
factor, is derived in Appendix B.3.

**What is differentiable.** The tree *structure* (which cells exist, which are opened) is fixed
geometry and carries no gradient; the multipole moments themselves are computed with
differentiable tensor ops from the node masses. Positions and masses are *inputs* rather than
learned parameters, so the far-field term $a_i^{\mathrm{far}}$ acts as a *fixed physical feature*
injected into the update, while the *learned* part is the near-field message function and the
update MLP. HMMP is differentiable in the sense that the whole forward map (fixed physical
feature → learned update → prediction) admits gradients end-to-end — not in the sense that the
tree is differentiated. This is a straight-through-estimator stand-in for the discrete open/close
choices, which receive no gradient because they are determined by geometry.

**Framework independence.** The Barnes–Hut octree and multipole expansion are a geometry-only
preprocessing module independent of the GNN framework: it emits (i) near-field neighbour pairs
and (ii) far-field cell-to-node pairs, which are converted into standard `edge_index` tensors
usable by PyG/DGL-style scatter-add message passing.

---

### 4. Experiments

**Setup.** CAMELS `L25n256` `snapshot_014` (box 25 Mpc/h, $z \approx 6$, $\Omega_m = 0.3$,
$h = 0.6711$); PartType1 dark matter, 16.7M particles subsampled to 2.3M; positions rescaled to
$[0,25)$ Mpc/$h$. Opening angle $\theta = 0.5$ and monopole only ($p = 0$) unless a setting is
explicitly varied; softening $\epsilon = 10^{-4}$; octree `max_leaf` = 16, `max_depth` = 20
(sweeps) or 24 (exact-N-body check). Hardware: $1 \times$ NVIDIA A800 80 GB. Every experiment
below uses the protocol of §3.1: real CAMELS particles, the brute-force exact sum as ground truth,
and $\theta = 0.5$ unless a setting is stated.

#### 4.1 Agreement with exact N-body forces

On $N = 2{,}000$ particles the *complete* operator — exact near-leaf sums plus the truncated
monopole far field — matches the brute-force exact Newtonian acceleration with **global relative
error 0.019235** and **direction cosine 0.999815** (`scripts/exact_nbody.py`).

**Table 1: agreement with a brute-force exact N-body force** ($N = 2{,}000$, $\theta = 0.5$,
softening $\epsilon = 10^{-4}$). The stored artifact keys are named `far_field_*`, but the
measured quantity is the *complete* operator ($a^{\mathrm{far}} + a^{\mathrm{leaf}}$), never the
far field alone; see §D3. The global error is the ratio of field norms, not a per-particle mean.

| Quantity | Value |
| --- | --- |
| Global relative force error | **0.019235** |
| Direction cosine | **0.999815** |
| Exact $O(N^2)$ sum (s) | 0.047402 |
| Barnes–Hut operator (s) | 0.141805 |

**What this does and does not establish.** It is a *small-scale* check: at $N = 2{,}000$ the
octree is shallow and few far cells are ever admitted, so it shows the near/far split reconstructs
the force correctly at that depth. It does **not** show that the operator attains 2% accuracy at
$N = 2.3$M, and we do not claim that.

**At $N = 2{,}000$ the tree is the slower option** (0.141805 s against 0.047402 s for the direct
sum). Barnes–Hut buys asymptotic scaling, not small-$N$ speed; the crossover lies above this
scale, and §4.3 measures where the operator actually pays.

**At shallow depth the near-leaf sums carry most of the residual.** At the same $N$ and $\theta$,
the monopole *far field alone* has mean per-particle relative error **0.041258** and mean cosine
**0.999254**. **These two pairs of numbers come from different scripts and use different error
definitions** — a global norm ratio for the complete operator versus a per-particle mean for the
far field — so they are indicative rather than a like-for-like ablation. We quote them for one
narrow point only: the exact near-leaf contribution, not the multipole order, is what dominates
the remaining error at shallow tree depth.

#### 4.2 Multipole-order validation

A direct force-error test of the order dependence. The layer-count factor and the absolute
constant are out of reach, but the *order* dependence is not: raising $p$ by one multiplies the
truncation error by $R/r$, and because a Barnes–Hut cell is admitted only when $R/r < \theta$, the
ratio of consecutive-order errors must be proportional to $1/\theta$. We test this on the
*complete* physical operator — exact near-leaf sums plus the truncated far field — against a
brute-force exact $O(N^2)$ N-body force on the same particles and the same tree
(`scripts/sweep_multipole_order.py`).

**Table 2: direct force-error validation of the multipole-order prediction.** Entries are the
measured ratio of complete-operator errors, $p{=}0$ (monopole only) over $p{=}1$
(monopole $+$ quadrupole), **multiplied by $\theta$**.

| $\theta$ | 0.15 | 0.20 | 0.25 | 0.30 | 0.40 | 0.50 | 0.60 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| $N = 2{,}000$ | 1.284519 | 1.200701 | 1.161334 | 1.155304 | 1.178749 | 1.140095 | 1.018955 |
| $N = 8{,}000$ | 1.229770 | 1.177588 | 1.184927 | 1.226152 | 1.253123 | 1.216103 | 1.069849 |
| $N = 32{,}000$ | 1.177155 | 1.137761 | 1.130534 | 1.165891 | 1.238496 | 1.198116 | 1.063580 |

> Proposition 3.1 predicts this product to be **constant in $\theta$**. Over all **21** settings
> ($N \in \{2{,}000, 8{,}000, 32{,}000\}$, $\theta \in [0.15, 0.60]$) it is
> **$1.171843 \pm 0.064655$**, a relative scatter of **$5.5174\%$**. This is the multipole-order
> dependence — the *order* dependence that earlier drafts of this paper could not test, and that
> earlier drafts of this repository mislabelled as an opening-angle sweep. All entries are
> measured, none fitted, and the table is regenerated directly from the committed artifact
> `outputs/multipole_order_sweep.json` (see §D4).
>
> **Where it breaks.** At $\theta = 0.70$ the product no longer holds, and for $N \ge 8{,}000$ the
> errors leave the physical regime entirely: **$1.5 \times 10^{3}$** ($p{=}0$) and
> **$5.1 \times 10^{8}$** ($p{=}1$) at $N = 8{,}000$; **$2.3 \times 10^{2}$** and
> **$7.0 \times 10^{7}$** at $N = 32{,}000$. Raising the order makes this **worse**, not better,
> because a higher-order term diverges faster as $r \to 0$. The cause is that the Barnes–Hut
> opening test is a **centre-of-mass** criterion: it says nothing about whether the cell's mass is
> well separated from the query particle. A distance-to-cell (rather than distance-to-centre)
> criterion would be the principled fix. Every reported result uses $\theta = 0.5$, well inside
> the valid regime. That column is excluded from Table 2 and discussed in §5.
>
> **At the operating point $\theta = 0.5$** the quadrupole cuts the relative force error from
> **0.038582 / 0.040265 / 0.041258** to **0.016101 / 0.016555 / 0.018094** for
> $N = 32{,}000 / 8{,}000 / 2{,}000$ — a factor of **2.28–2.43** — and raises the direction
> cosine from **≈0.99927** to **≈0.99984**. That is the payoff of the order dependence the bound
> predicts, and it is essentially free in cost terms, because the quadrupole moments are already
> computed on every cell. The default operator nevertheless remains $p = 0$ (monopole only), so
> that the configuration validated here is the same one used in §4.1; we do not switch the
> operator between sections.

#### 4.3 Accuracy–cost scaling

**Forward-pass time.** Over the measured range $N = 1000 \to 20{,}000$ the operator's forward-pass
time grows **$20.245353\times$** (0.205239 s to 4.155135 s), far below the $400\times$ an $O(N^2)$
method would need, and bracketed by $O(N)$ ($20.000000\times$) and $O(N\log N)$
($28.673533\times$). We report that bracket rather than a fitted exponent: four points over a
$20\times$ range cannot separate $O(N)$ from $O(N\log N)$, and the brute-force comparison is
available only up to $N = 3{,}000$ before it becomes impractical.

**Table 3: forward-pass time of the HMMP operator versus $N$** at fixed configuration
(`scripts/scaling.py`).

| $N$ | HMMP time (s) | ratio vs $N{=}1000$ |
| --- | --- | --- |
| 1,000 | 0.205239 | 1.000000 |
| 3,000 | 0.611391 | 2.978921 |
| 10,000 | 2.169025 | 10.568291 |
| 20,000 | 4.155135 | 20.245353 |

The brute-force reference in the same harness is 0.016587 s at $N = 1{,}000$ and 0.178275 s at
$N = 3{,}000$; beyond that the $O(N^2)$ sum is abandoned. That is precisely why no crossover point
between the tree and the direct sum is quoted: we can see the tree is still slower at
$N = 2{,}000$ (Table 1) and that it scales better, but we have not measured where the two meet.

**Peak memory** (single forward pass, peak CUDA allocation, hidden 64,
`scripts/benchmark_memory.py`). With the interaction list uncapped, the peak grows from
159.85 MB at $N = 10{,}000$ to 11794.97 MB at $N = 2.3$M; with the list capped at $2.5$M entries
it is 3780.78 MB at $N = 2.3$M.

**Table 4: peak CUDA allocation for a single forward pass (MB), hidden 64.**

| $N$ | HMMP (uncapped) | HMMP (cap 2.5M) |
| --- | --- | --- |
| 10,000 | 159.85 | 159.85 |
| 50,000 | 665.64 | 635.85 |
| 100,000 | 791.57 | 671.37 |
| 200,000 | 1058.81 | 730.23 |
| 500,000 | 2251.80 | 997.96 |
| 1,000,000 | 4820.69 | 1652.02 |
| **2,300,000** | **11794.97** | **3780.78** |

> **The capped and uncapped series are *different configurations* and must not be read as a
> function of $N$ alone.** The cap is what the single-device 2.3M forward passes used. Both series
> stay far inside one 80 GB device at $2.3$M, which is the entire content of the $2.3$M claim: the
> operator's *interaction-list memory* is the binding constraint that an $O(N^2)$ method cannot
> meet, and it is met here. That is a **feasibility** statement, **not an accuracy** statement.
> Also, these are `no_grad` forward-pass numbers and must not be read as a training budget.

**The bound's opening-angle dependence.** A separate sweep varies the *opening angle* $\theta$ at
fixed multipole truncation (monopole only, $p = 0$); the measured relative force error falls
monotonically as the criterion tightens: **0.0312507, 0.0116907, 0.0055946, 0.0032196, 0.0020573,
0.0014014**. The comparison curve stored alongside is a *scaling proxy*, not Proposition 3.1
evaluated with realised constants, so what this supports is narrow: the error decreases with
tighter opening, consistent with the $R/r$ dependence. It does **not** measure the *order*
dependence, because $p$ never changes here — that is §4.2, and the two sweeps must not be
conflated. The artifact stores this $\theta$-sweep under the key `error_vs_order`, although
$\theta$ is the swept variable; we flag the misnomer in §D3 so it is not mistaken for an order
sweep by a reader of the artifacts.

**What these tables are not.** The time table, the memory table and the opening-angle error curve
measure three different quantities and must not be combined into a single curve. None of them is a
full-simulation wall-clock. We deliberately report no such number: the operator's cost inside a
production loop depends on how often the particle set changes, and therefore how often the cached
tree and interaction list must be rebuilt — which we have not benchmarked. The caching result is a
statement about repeated calls on a *static* particle set, which also means the operator is not
adaptive: any change to the positions invalidates the tree.

**Figure 1.** Left: measured HMMP opening-angle error versus $\theta$ (monopole only), with the
geometric comparison curve. Right: forward-pass time versus $N$.
![Figure 1 summary](figures/fig1_summary.png)

---

### 5. Discussion and Limitations

- **Where the Barnes–Hut opening criterion stops being valid.** The opening test is a
  *centre-of-mass* criterion: it says nothing about whether a cell's *mass* is well separated from
  the query particle. At $\theta \le 0.60$ this is harmless and the $(R/r)^{p+2}$ scaling holds to
  $5.5174\%$. At $\theta = 0.70$ it fails outright: the complete operator's relative force error
  reaches $1.5 \times 10^{3}$ ($p{=}0$) and $5.1 \times 10^{8}$ ($p{=}1$) at $N = 8{,}000$, and
  $2.3 \times 10^{2}$ / $7.0 \times 10^{7}$ at $N = 32{,}000$. **Raising the multipole order makes
  this failure worse**, because a higher-order multipole diverges faster as $r \to 0$, so a badly
  placed cell is punished more severely — the opposite of the monotone improvement seen in the
  valid regime. Every result in this paper uses $\theta = 0.5$, well inside the valid regime. The
  principled fix is a distance-to-cell rather than distance-to-centre-of-mass criterion; we have
  not implemented it, and we report the breakdown rather than trimming the sweep to hide it.
- **What the bound covers, and what it does not.** Proposition 3.1 bounds the far-field multipole
  truncation of the physical operator. It says nothing about the near-leaf sums or the $k$-NN edge
  sums, which are computed exactly and carry no truncation error, and it says nothing about any
  downstream learned objective. The layer-count factor $(1-\beta^{K})/(1-\beta)$ and the absolute
  value of $C_p$ remain *unverified*: we report no bound-versus-measurement ratio. The *order*
  dependence is the one structural prediction we do test, and it is tested on the complete
  operator against a brute-force exact force.
- **Cost profile.** The interaction list is cached across evaluations, which is what makes repeated
  calls on a fixed particle set cheap — but it also means the operator is not adaptive: any change
  to the positions invalidates the tree. At $N = 2{,}000$ the tree is *slower* than the direct sum
  (Table 1), so the operator only pays above a crossover scale that §4.3 brackets but does not pin
  down. A reader who needs that crossover precisely will have to measure it on their own particle
  distribution.
- **Scale of the verification.** The exact-force agreement is measured at $N = 2{,}000$ and the
  opening-angle sweep at $N = 1{,}000$; the $2.3$M result is a **memory-and-feasibility** result,
  not a measured accuracy result at that scale. The gap between "fits at $2.3$M" and "is accurate
  at $2.3$M" is the largest open item in this paper, and we name it here rather than leave it
  implied by proximity in a table. Extending the brute-force comparison to $N \sim 10^5$ by
  sampling query nodes is the natural next step, together with replacing the centre-of-mass opening
  test with a distance-to-cell criterion — which we regard as a **correctness fix rather than an
  improvement**.
- **Data.** Results are on a CAMELS N-body snapshot ($z \approx 6$, box 25 Mpc/h), not
  observational galaxy data. Generalisation to light-cone / survey data is future work.
- **Withdrawn downstream application.** As stated at the top of this document, an earlier version's
  density-reconstruction comparison was withdrawn because of a target leak in the feature
  construction. We keep the note here rather than silently dropping the section, because the
  withdrawal is itself part of the record (§D1).

---

### 6. Conclusion

We presented Laniakea-HMMP, a differentiable Barnes–Hut operator built on an explicit near/far
decomposition: exact near-leaf sums plus a truncated multipole far field over a cached octree. We
gave a remainder bound on the far-field truncation (Proposition 3.1), with the multipole remainder
A3 derived rather than asserted, and verified its *order* dependence directly — the product of the
consecutive-order error ratio with the opening angle is constant at **$1.171843 \pm 0.064655$**
over **21** settings, a scatter of **$5.5174\%$**. The complete operator matches a brute-force
exact N-body force to global relative error **0.019235** with direction cosine **0.999815** at
$N = 2{,}000$; its forward-pass time grows **$20.245353\times$** over $N = 1000 \to 20{,}000$,
bracketing $O(N\log N)$; and peak memory stays within $O(N\log N)$ up to **$2.3$M particles**. We
also delimit the regime in which the centre-of-mass opening criterion fails outright, at
$\theta = 0.70$.

**Our honest reading is that the strongest claims here are the operator's verified order
dependence and its measured cost profile**, not end-to-end accuracy at the largest scale: the exact
force comparison has so far been run only on small, shallow trees. Extending it to
$N \sim 10^5$ by sampling query nodes, and replacing the centre-of-mass opening test with a
distance-to-cell criterion, are the natural next steps — and we regard the second as a correctness
fix rather than an improvement.

Every number in this paper is produced by a script in the accompanying repository, which is tagged
`v1.0-paper`; the appendix gives the data, preprocessing, hardware and script → result mapping, and
the disclosed defects we found while assembling it.

---

### Appendix A — Differentiability of HMMP

The octree traversal involves discrete decisions (distance-threshold comparisons) that are not
differentiable. We decouple the geometry-only octree construction (a fixed computational graph)
from the learned message passing: the tree and interaction list are computed once from the input
positions and treated as constants during training, so gradients flow only through the continuous
message functions (the near-field $k$-NN aggregation and the multipole `UPDATE`). This is a
straight-through-estimator stand-in for the discrete open/close choices; they receive no gradient,
as they are determined by geometry. We do not claim differentiability with respect to the tree
structure itself; the error introduced by the hierarchical approximation, rather than by
differentiability, is what Proposition 3.1 bounds.

---

### Appendix B — Proof of Proposition 3.1

**Setup.** Fix a graph $G$ with node features $\{h_i\}$. For each node $i$, the interaction list is
partitioned into a near set $\mathcal{N}(i)$ (exact leaf sums and $k$-NN edges) and a far set
$\mathcal{C}_i$ of cells. A cell $c$ with size $R_c$ at distance $r_{ic}$ is placed in
$\mathcal{C}_i$ iff $R_c/r_{ic} < \theta$; otherwise it is opened and its children are considered.
The physical operator evaluated by HMMP is
$a_i^{\mathrm{phys}} = \sum_{j \in \mathcal{N}(i)} m_{j \to i} + \sum_{c \in \mathcal{C}_i} \hat a_{c \to i}^{(p)}$,
with $m_{j \to i} = m_j(x_j - x_i)/\|x_j - x_i\|^3$.

**Assumption A1 (Lipschitz update).** The per-layer update $\phi$ is $\ell$-Lipschitz:
$\|\phi(u) - \phi(v)\| \le \ell\|u - v\|$.

**Assumption A2 (contractive aggregation).** The aggregation operator `AGG` is $\alpha$-contractive:
$\|\mathrm{AGG}(\{h_j\}) - \mathrm{AGG}(\{h_j'\})\| \le \alpha \max_j \|h_j - h_j'\|$. We
additionally require the *effective* per-layer contraction to satisfy $\beta := \ell\alpha < 1$.

**Assumption A3 (multipole remainder).** For a cell $c$ of size $R_c$ at distance
$r_{ic} > R_c/\theta$,
$\|\hat a_{c \to i}^{(p)} - a_{c \to i}^{\mathrm{exact}}\| \le C_p M_c R_c^{p+2}/r_{ic}^{p+4}$.
For the monopole ($p = 0$) this is the familiar $C_0 M_c R_c^{2}/r_{ic}^{4}$: relative to the
monopole force $M_c/r_{ic}^{2}$ it is exactly of order $(R_c/r_{ic})^{2}$.

**Step 1 (far-field truncation error at a single node).** Summing A3 over the far set and
factoring out the opening ratio,
$\|a_i^{\mathrm{far}} - a_i^{\mathrm{far,exact}}\| \le C_p\,\theta^{\,p+2}\sum_{c \in \mathcal{C}_i} M_c/r_{ic}^{2}$,
where the last inequality uses the opening criterion. The near field is exact by construction, so
$\|a_i^{\mathrm{phys}} - a_i^{\mathrm{exact}}\| \le C_p\,\theta^{\,p+2}\sum_{c \in \mathcal{C}_i} M_c/r_{ic}^{2}$.

**Step 2 (from opening angle to $R/r$).** Two lengths appear and they are *not* the same symbol.
Write $r_{ic}$ for the distance from node $i$ to a particular far cell $c$, and let
$r := \min_{c \in \mathcal{C}_i} r_{ic}$ be the *closest* such distance. Every far cell satisfies
$R_c/r_{ic} < \theta$, and writing $R$ for a common upper bound on the cell size, the remaining sum
obeys $\sum_c M_c/r_{ic}^{2} \le M_{\rm tot}/r^{2}$ *with $r$ the closest distance* — it would not
hold for an average $r_{ic}$. We flag that this step is deliberately loose: whenever the far cells
span a wide range of distances it replaces the true (smaller) sum by its worst case, which is one
reason $C_p$ stays symbolic rather than tight. Hence
$\|a_i^{\mathrm{phys}} - a_i^{\mathrm{exact}}\| \le C_p\,(M_{\rm tot}/r^2)(R/r)^{p+2}$. Relative to
the monopole force scale $M_{\rm tot}/r^2$ this is exactly the factor $(R/r)^{p+2}$, which is the
form quoted in Proposition 3.1; the prefactor is problem-dependent but independent of the network,
so we absorb it into $C_p$ and carry the feature-scale factor $\|h\|$ for dimensional consistency.

**Step 3 (propagation through $K$ layers).** With $e_i^k = h_i^k - h_i^{k,\mathrm{exact}}$ and
$\epsilon_i := \|a_i^{\mathrm{phys}} - a_i^{\mathrm{exact}}\|$, A1 and A2 give
$\|e_i^{k+1}\| \le \ell(\alpha \max_j \|e_j^k\| + \epsilon_i)$. Taking the max over nodes,
$\|e^{k+1}\| \le \beta\|e^k\| + \ell\epsilon$, and unrolling from $k = 0$ (where $e^0 = 0$, since
inputs are identical),
$\|e^{K}\| \le \ell\epsilon \sum_{k=0}^{K-1}\beta^k = \ell\epsilon(1 - \beta^{K})/(1 - \beta)$,
which converges under A2's effective-contraction condition.

**Step 4 (combining).** Substituting Step 2 into Step 3 and absorbing $\ell$ into $\gamma$,
$\|\mathrm{HMMP}(G) - \mathrm{Exact}(G)\| \le \gamma C_p (R/r)^{p+2}\|h\|(1 - \beta^{K})/(1 - \beta)$.
This is the statement of Proposition 3.1. $\square$

#### Appendix B.1 — Derivation of A3 (the multipole remainder)

**Step A (which potential term is omitted).** Shift the origin to the cell's centre of mass, so
$\sum_a m_a y_a = 0$ and $|y_a| \le R_c$. For $r = |x| > R_c$ the standard expansion gives
$\sum_a m_a/|x - y_a| = \sum_{n \ge 0} Q_n(\hat x)/r^{n+1}$ with
$Q_n(\hat x) := \sum_a m_a |y_a|^n P_n(\cos\gamma_a)$. Then $Q_0 = M_c$ and
$Q_1 = \hat x \cdot \sum_a m_a y_a = 0$ *identically*. Truncating at order $p$ therefore retains
$n \le p+1$ (the $n = 1$ term contributes nothing), so the first *omitted* term is $n = p+2$ and
the potential remainder is $\mathcal{R}_p(x) = \sum_{n \ge p+2} Q_n(\hat x)/r^{n+1}$ with
$|Q_n(\hat x)| \le \sum_a m_a |y_a|^n \le M_c R_c^{n}$. **This is the index shift**: because the
dipole vanishes, "order $p$" first omits $R^{p+2}$, not $R^{p+1}$ — which is why the monopole's
leading remainder carries $R^2$.

**Step B (from potential to force).** The acceleration is $a = -\nabla\Phi$ and the potential error
is $\Phi_{\mathrm{err}} = -G\mathcal{R}_p$, so the force error is $G\nabla\mathcal{R}_p$.
Differentiating one term $h_n(x) = Q_n(\hat x)/r^{n+1}$ gives
$\partial_k h_n = \partial_k Q_n(\hat x)/r^{n+1} - (n+1)Q_n(\hat x)\hat x_k/r^{n+2}$ with
$|\partial_k Q_n(\hat x)| \lesssim n M_c R_c^{n}/r$, using that $Q_n$ is a spherical harmonic of
degree $n$ in $\hat x$, so its angular gradient scales as $n$. Hence
$|\partial_k h_n| \lesssim (2n+1)M_c R_c^{n}/r^{n+2}$. Summing over $n \ge p+2$ and bounding the
resulting geometric series by its first term times $1/(1-\theta)$ — legitimate because the opening
criterion enforces $R_c/r < \theta$ —
$\|\nabla\mathcal{R}_p\| \le C_p M_c R_c^{p+2}/r^{p+4}$ with
$C_p \lesssim (2p+5)/(1-\theta)$, which is A3.

**What remains assumed.** The factor $(2p+5)/(1-\theta)$ is explicit, but the $\lesssim$ hides
(i) the angular-gradient constant and (ii) the moment bound
$\sum_a m_a|y_a|^{p+2} \le M_c R_c^{p+2}$, which is loose for a cell whose mass concentrates near
its centre. We therefore keep $C_p$ symbolic throughout and test only the *scaling* in $\theta$ and
in $p$ — which is exactly what §4.2 measures.

#### Appendix B.2 — Remarks

- **Remark B.1 (monopole case, and what is measured).** With $p = 0$,
  $(R/r)^{p+2} = (R/r)^2$, recovering the form quoted in the main text. Retaining the quadrupole
  ($p = 1$) gives $(R/r)^3$, i.e. a faster decay. **This order dependence is measured directly**
  in §4.2. What is *not* measured is the layer-count factor or the absolute constant $C_p$.
- **Remark B.2 (scope).** The bound covers the far-field multipole truncation only. The near-leaf
  sums and the $k$-NN edge sums are computed exactly and contribute no truncation error. The bound
  therefore controls the physical operator $a^{\mathrm{phys}}$, *not* any downstream learned
  objective, which would also depend on the learned message function and the update MLP.
- **Remark B.3 (constants are not fitted).** The constants $\ell, \alpha, C_p, \gamma$ enter as
  upper-bound factors. We do not fit them to the measured errors. What the experiments test is the
  bound's functional form: its dependence on the *opening angle* and on the *multipole order* (the
  $1/\theta$ ratio between $p{=}0$ and $p{=}1$, §4.2). The layer-count factor is not isolated by
  any experiment, and a fully quantitative bound-versus-measurement ratio is therefore not
  reported.
- **Remark B.4 (what $C_p$ contains).** In Step 2 the single-node error carries the explicit
  prefactor $M_{\rm tot}/r^2$, i.e. the monopole force scale. Absorbing it into $C_p$ does not
  affect the bound's dependence on $p$, $\theta$ or $K$. The consequence is that $C_p$ now
  silently contains a mass-distribution- and geometry-dependent factor that we make no attempt to
  bound tightly, so $C_p$ is a symbol for "some constant of the mass distribution and the tree",
  not a computable number. This is precisely why the experiments verify the *scaling* and not the
  *constant*.

#### Appendix B.3 — The layer recursion

Each layer applies
$h_i^{k+1} = \phi(h_i^k, \mathrm{AGG}(\{h_j^k\}_{j \in \mathcal{N}(i)}), a_i^{\mathrm{phys}})$, so
with A1 and A2 the recursion is $\|e^{k+1}\| \le \beta\|e^{k}\| + \ell\,\epsilon_{\rm trunc}$,
unrolling to $\|e^{K}\| \le \ell\epsilon_{\rm trunc}(1 - \beta^{K})/(1 - \beta)$.

---

### Appendix C — Reading the cost tables

The time table, the memory table and the opening-angle error curve measure three different
quantities and must not be combined into a single curve:

- **Forward-pass time** (Table 3) is a single forward pass on a controlled particle set of
  increasing $N$ at a fixed configuration. It is the only time measurement here that varies $N$
  cleanly.
- **Peak memory** (Table 4) is the peak CUDA allocation of a single forward pass. The capped and
  uncapped interaction-list series are *different configurations*, so the two are not one function
  of $N$.
- **Opening-angle error** (§4.3) is a force-accuracy measurement, not a cost measurement.

None of these is a full-simulation wall-clock. We deliberately report no such number: the
operator's cost inside a production loop depends on how often the particle set changes, and
therefore how often the cached tree and interaction list must be rebuilt, which we have not
benchmarked. The caching result is a statement about repeated calls on a *static* particle set.

---

### Appendix D — Disclosed defects and provenance

We list the defects found while assembling this paper, including the one that cost us an entire
results section, because the numbers above are only as trustworthy as this list is complete.

**(D1) Withdrawn downstream experiments: a target leak in the feature construction.** An earlier
version of this work trained all models to regress per-particle log-density from node features and
reported a comparison against graph baselines. **We withdrew that section entirely.** The cause is
in `src/laniakea_hmmp/data/graph.py`: node features were built as
$x = [\log(1+\rho), \sigma_v]$, where $\rho$ is the *target* density and $\sigma_v$ was computed as
a per-axis standard deviation over *all* particles and then broadcast to every node — a global
constant. Consequently the first feature was *bit-identical* to the regression target (maximum
absolute difference $0.000 \times 10^{0}$, Pearson $r = 1.00000000$, so a model that copies the
feature scores MSE $= 0$), and the second feature carried no information whatsoever. Every model in
that comparison therefore sat at or near the predict-the-mean floor (held-out MSE 0.031807), and
the differences between them measured almost nothing. The defect is fixed and covered by a
regression test. *No result in this paper depends on the former node features*, because the
operator experiments take only positions and masses as input.

**(D2) The quadrupole far-field term was wrong, and is fixed.** It was implemented as
$0.5(\hat r^{\top} D \hat r)\hat r/r^{3}$, which has the wrong radial power, omits the $D\hat r$
term, drops the trace, and carries the wrong sign; it made the far field roughly $20\times$ *worse*
than the monopole alone. The correct form now used is
$0.5[-6(D\hat r) - 3\,\mathrm{tr}(D)\hat r + 15(\hat r^{\top} D\hat r)\hat r]/r^{4}$ with
$D = \sum_j m_j (y_j - c)(y_j - c)^{\top}$. It is pinned by an exact increment identity for two
equal masses, $\Delta a = -6md^{2}/R^{4}$, which the old code missed by a factor of $\sim 4000$,
and by nine unit tests. The corrected term is what produces the $2.28$–$2.43\times$ improvement
reported in §4.2; without it the quadrupole made results worse, which is the failure mode this test
now prevents.

**(D3) Artifact key names that do not mean what they say.** Two stored keys are misleading.
`far_field_rel_error` and `far_field_cosine` in `outputs/exact_nbody.json` hold the error of the
*complete* operator ($a^{\mathrm{far}} + a^{\mathrm{leaf}}$): the generating script computes them
from that sum and says so in a comment, but the key names were never corrected. Separately,
`scaling.json:error_vs_order` is an *opening-angle* sweep — its generating function maps an index
$p$ to $\theta = \max(0.05, 0.7/(1+0.5p))$ and never changes the multipole order. Both are flagged
in the main text at the point of use, so that a reader who opens the artifacts is not misled.

**(D4) A sweep table transcribed from a different run.** The consecutive-order-ratio times $\theta$
grid printed in earlier drafts differed from the committed artifact
`outputs/multipole_order_sweep.json` in the fifth and sixth decimal place (for example 1.229750
against 1.229770), while its summary statistics matched the artifact *exactly*. That combination
means the summary was computed from the artifact and the grid transcribed from an earlier run of
it. Table 2 is now regenerated directly from the committed file.

**(D5) An inert seed control.** In the training scripts used before the rewrite, `--seed` seeded
only a numpy RNG that was never consumed, so it controlled neither the model initialisation nor the
train/validation split — which is why two nominally identical runs disagreed. The affected scripts
now seed torch (CPU and CUDA) before model construction and before the split is drawn, and every
result file records its full configuration. The experiments in this paper that involve no training
are unaffected by this defect.

---

### Reproducibility

- **Data.** CAMELS IllustrisTNG `L25n256`, realisation `CV_14`, `snapshot_014` ($z \approx 6$, box
  25 Mpc/$h$, $\Omega_m = 0.3$, $h = 0.6711$). Download: `scripts/download_camels.py` (public
  Flatiron mirror; the CAMELS public data release [Villaescusa-Navarro et al., 2023] is the durable
  route if the mirror path changes). Reader/adapter: `src/laniakea_hmmp/data/camels.py`.
  PartType1 dark matter, 16.7M particles subsampled to 2.3M.
- **Operator configuration.** Opening angle $\theta = 0.5$ and monopole only ($p = 0$) unless a
  setting is explicitly varied; softening $\epsilon = 10^{-4}$; octree `max_leaf` = 16,
  `max_depth` = 20 (sweeps) or 24 (exact-N-body check). Positions rescaled to $[0,25)$ Mpc/$h$. The
  octree and interaction list are built once per particle set and cached across repeated
  evaluations, which is the configuration the memory numbers assume.
- **Script → result.** `scripts/exact_nbody.py` (Table 1); `scripts/sweep_multipole_order.py`
  (Table 2 and the $\theta = 0.70$ breakdown); `scripts/scaling.py` (Table 3 and the opening-angle
  error curve); `scripts/benchmark_memory.py` (Table 4). The theory note `docs/DERIVATION.md`
  records the bound's assumptions and closure, and `docs/PROVENANCE.md` maps every number in this
  paper to the artifact that produced it, including the artifacts behind the withdrawn experiments
  listed in Appendix D.
- **Hardware.** $1 \times$ NVIDIA A800 80 GB. Every number in this paper is from a single device;
  the $2.3$M row is a forward pass, not a distributed training run.
- **Code version and tests.** All reported numbers were produced from repository state tagged
  `v1.0-paper`; dependencies are pinned in `pyproject.toml`. The CPU test suite passes in full;
  `tests/test_camels_adapter.py` additionally requires `h5py` and is the one module that cannot be
  collected without it.
- **Superseded guide.** `docs/REPRODUCTION.md` predates the withdrawal in Appendix D and still
  documents the reconstruction / baseline / cross-simulator experiments. It is retained for the
  hardware and data-preparation steps; where it disagrees with `docs/PROVENANCE.md` or with this
  document, those take precedence.

---

### References

- Barnes, J. & Hut, P. (1986). A hierarchical O(N log N) force-calculation algorithm.
  *Nature*, 324, 446–449.
- Battaglia, P. et al. (2016). Interaction networks for learning about objects, relations and
  physics. *NeurIPS*.
- Bronstein, M. et al. (2021). Geometric deep learning: grids, groups, graphs, geodesics, and
  gauges. *arXiv:2104.13478*.
- Chen, J. et al. (2018). FastGCN: fast learning with graph convolutional networks via importance
  sampling. *ICLR*.
- Greengard, L. & Rokhlin, V. (1987). A fast algorithm for particle simulations. *Journal of
  Computational Physics*, 73, 325–348.
- Greydanus, S. et al. (2019). Hamiltonian neural networks. *NeurIPS*.
- Hamilton, W. et al. (2017). Inductive representation learning on large graphs. *NeurIPS*.
- He, S. et al. (2019). Learning to predict the cosmological structure formation. *PNAS*,
  116(28), 13825–13832.
- Kvasiuk, O. et al. (2024). Reconstruction of continuous cosmological fields from discrete tracers
  with graph neural networks. *arXiv:2411.02496*.
- Lanusse, F. et al. (2021). Deep generative models for cosmological simulations. *NeurIPS*
  (workshop).
- Ntampaka, M. et al. (2019). A deep learning approach to galaxy cluster X-ray masses. *ApJ*,
  876, 62.
- Pfaff, T. et al. (2021). Learning mesh-based simulation with graph networks. *ICLR*.
- Sanchez-Gonzalez, A. et al. (2020). Learning to simulate complex physics with graph networks.
  *ICML*.
- Satorras, V. et al. (2021). E(n) equivariant graph neural networks. *ICML*.
- Villaescusa-Navarro, F. et al. (2023). The CAMELS project: public data release. *ApJS*, 265, 54
  (arXiv:2201.01300).
- Ying, R. et al. (2018). Hierarchical graph representation learning with differentiable pooling.
  *NeurIPS*.
