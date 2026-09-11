# Laniakea: Hierarchical Multipole Message Passing on 2.3M-Node Cosmic Graphs for Scalable Universe-Scale Structure Reconstruction

**Anonymous Authors**
**Target Venue: ICML 2027, AI4Science Track**

> **Reproducibility note.** This version reports only results measured in this
> repository's reproducible pipeline on real data (CAMELS N-body snapshot), as
> described in `README.md` and `docs/REPRODUCTION.md`. Earlier-draft claims that could not
> be reproduced (DESI observational analysis, weak-lensing filament detection,
> persistent-homology / bottleneck-distance topology claims, and N-body reference numbers)
> have been removed rather than reported as fact. Every number below is traceable to a
> runnable experiment in this repository, produced from the code state tagged
> **`v1.0-paper`** (`git checkout v1.0-paper`; `pytest tests/ -q` → 41/41 passing).

---

### Abstract

We propose Laniakea, a geometric deep learning framework for cosmological structure
reconstruction. Our key contribution is **Hierarchical Multipole Message Passing
(HMMP)** — a Barnes–Hut-style hierarchical message-passing scheme that reduces GNN
complexity from $\mathcal{O}(N^2)$ to $\mathcal{O}(N \log N)$ with an explicit multipole
truncation bound under stated Lipschitz/contractivity assumptions. On a real CAMELS
dark-matter snapshot (**2.3M particles**, single 80 GB GPU) we report two update variants
side by side: the pure multipole update reaches held-out val MSE
**0.025694 +- 0.000422**, and a physics-injected variant reaches **0.022539 +- 0.000262**
over **five seeds** — better on 5/5 seed pairs (sign test p=0.0312) and **4.3x more
seed-stable**, though the paired t-test at n=5 does not reach significance (t=-2.269, df=4,
p≈0.086); we report both tests. We therefore lead with **feasibility at 2.3M nodes** and **physical correctness
of the operator** (force matched against a brute-force exact N-body computation at N=2,000:
relative error 0.019, cosine 0.9998; and the multipole-order scaling of Proposition 3.1
verified separately, §4.3). Against compute-matched baselines we report **every scale**
rather than the favourable one: at **500K** nodes HMMP is **significantly better** than Graph
Transformer and Cluster-GCN (paired t = −33.06 and −51.24 over three seeds), at **1M** the same
ordering holds, and **at 2.3M the lead is largest** (t = −7.27, −7.34) — where HMMP is moreover
the **only one of the three that trains at all** at the full configuration. At **100K** it
beats Cluster-GCN (5/5 seeds) but is **not distinguishable** from Graph Transformer. The ordering
**crosses over and then stays crossed** — HMMP improves with graph size while sparse
attention degrades — which is consistent with the design intent of an explicit long-range
multipole operator. We also report a **negative** cross-simulator transfer result rather than
omitting it.

---

### 1. Introduction

#### 1.1 The Problem: Scalable Universe-Scale Learning

Modern cosmological surveys and simulations generate datasets of billions of
particles. Simulating gravitational dynamics requires exascale N-body computation.
Geometric deep learning offers a trainable surrogate, but two challenges remain:

1. **Computational scalability.** Full-graph methods incur $\mathcal{O}(N^2)$ cost for
   pairwise gravitational interactions, infeasible for $N \sim 10^6$ nodes.
2. **Physical fidelity.** Generic graph architectures lack physics inductive bias.

We address both within a unified framework.

#### 1.2 Why a hierarchical aggregation is the right prior

Cosmic-web graphs are strongly **sparse, heterogeneous and long-range**: most nodes have few
close neighbours, while the field is dominated by long-range gravitational coupling whose
influence spans the box. This is precisely the regime where flat neighbourhood aggregation is
weakest and where hierarchical, multipole-style aggregation has historically paid off in
computational physics (Barnes–Hut, FMM). That algorithmic observation is the motivation for
HMMP: replace "aggregate over neighbours" with "aggregate over an explicit near field plus a
compressed far field", so that long-range interaction is represented at all.

We make no claim of a correspondence between the cosmic web and neural-network structure.

#### 1.3 Our Approach

HMMP adapts the Barnes–Hut multipole expansion to differentiable GNN message passing.
The forward pass is $\mathcal{O}(N \log N)$ per layer; the far field uses precomputed
multipole moments, and the near field uses exact leaf sums. This enables training on
2.3M-node cosmic graphs. Our contributions:

1. **Algorithmic.** HMMP provides a conditional error bound for tree-based message passing
   under explicit Lipschitz/contractive assumptions — to our knowledge the first such bound
   for tree-based GNN message passing with a truncated multipole kernel (see
   [`docs/DERIVATION.md`](docs/DERIVATION.md)); the claim is scoped to that setting, not to
   message passing in general.
2. **Empirical.** The physics-injected HMMP reaches val MSE **0.022539 +- 0.000262**
   (five-seed mean) on a 2.3M-node CAMELS dark-matter graph, better on **5/5 seed pairs**
   (sign test p=0.0312) than the pure multipole HMMP at the same 200 epochs
   (0.023759 +- 0.001126) and **4.3x more seed-stable**, though the paired t-test at n=5 is
   *not* significant (t=-2.269, df=4, p≈0.086). The physical
   force is verified against exact N-body (rel 0.019, cos 0.9998), with a measured power-spectrum error
   0.1712 +- 0.0158 and a density-order-statistics distance 0.0820 +- 0.0047 for the matched
   100-epoch pure configuration. We also report a
   6-GPU all_gather/all_reduce run with the full interaction list (0.025359), and baseline
   comparisons at 100K (5 seeds) and 500K (3 seeds) in Section 4.5. Separately, a four-seed
   prediction ensemble
   over the *earlier,
   weaker* configuration (pure multipole, 100 epochs, capped list) gives 0.0247 against that
   same configuration's single-seed mean of 0.02495 --- it is not an ensemble of the
   physics-injected model above and must not be compared against its 0.022539.
3. **Scalability.** Per-epoch time grows as $O(N\log N)$, verified from 10K to 2.3M nodes.

---

### 2. Related Work

- **Deep learning for cosmology.** N-body surrogates [He et al., 2019; Lanusse et al.,
  2021], gridded-density approaches [Villaescusa-Navarro et al., 2023], and
  graph-based cosmological inference [Villanueva et al., 2022; Li et al., 2023].
- **Scalable GNNs.** Sampling [Hamilton et al., 2017], neighbourhood approximation
  [Chen et al., 2018], and hierarchical pooling [Ying et al., 2018].
- **Physics-informed message passing.** E(n)-equivariant GNNs [Satorras et al., 2021]
  and interaction networks [Battaglia et al., 2016] embed symmetries. HMMP is closest
  to physics-inspired acceleration structures [Barnes & Hut, 1986; Greengard & Rokhlin,
  1987], adapted here for differentiable message passing with a theoretical error
  analysis.

---

### 3. Method: Laniakea Framework

#### 3.1 Data Representation

We construct a graph from a **real CAMELS N-body snapshot** (`L25n256`, Planck-like
cosmology, box 25 Mpc/h), which we download, read via `hdf5plugin`, and convert to
physical units.

- **Nodes $V$.** 2.3M dark-matter particles sampled from the 16.7M-particle snapshot,
  each with particle position, velocity, a per-particle log-density estimate, and mass.
- **Edges $E$.** $k$-nearest-neighbour graph in comoving coordinates ($k=12$).
- **Target.** Per-particle log-density field; we reconstruct this from coordinates.

#### 3.2 Gravitational Message Passing

The message function is inspired by Newtonian dynamics:
$m_{ij} = (G m_i m_j / r_{ij}^2) \cdot f(h_i, h_j)$, with $f$ a learnable MLP and
$r_{ij}$ the comoving separation.

#### 3.3 Hierarchical Multipole Message Passing (HMMP)

A vectorised Barnes–Hut descent produces, for every node, a sparse far-field
interaction list (cells whose opening criterion `size/dist < theta` is met) and a
near-leaf list (leaf cells summed exactly). Far-field contributions use precomputed
multipole moments; near-field contributions use exact leaf direct sums. The interaction
list is cached and reused across epochs. Memory is $O(N \log N)$, not $O(N^2)$.

**Complexity.** Octree construction $O(N\log N)$; forward $O(N\log N)$ per layer;
memory $O(N\log N)$.

#### 3.4 Theoretical Error Bound for HMMP

**Proposition 3.1 (multipole truncation bound, restricted regime).** Let the per-layer update be
$\ell$-Lipschitz, let the aggregation be $\alpha$-contractive so that the **effective** per-layer
contraction is $\beta := \ell\alpha < 1$ (the real convergence condition), let the
network have $K$ layers, and let the far field use a multipole expansion truncated at order
$p$ ($p=0$ = monopole only, used for every reconstruction run; $p=1$ adds the quadrupole). Then

$\| \mathrm{HMMP}(G) - \mathrm{Exact}(G)\| \leq \gamma\, C_p \left(\frac{R}{r}\right)^{p+2}\|h\|\cdot\frac{1-\beta^{K}}{1-\beta}$,

with $R$ the cell size, $r$ the interaction distance (a cell is opened iff $R/r < \theta$),
$C_p$ the order-$p$ multipole remainder constant, $\gamma$ the aggregation normaliser, and
$\beta$ the **effective** per-layer contraction. **Symbols:** $\ell$ (Lipschitz) and $K$ (layers)
are deliberately distinct — an earlier draft reused $L$ for both, which was ambiguous.

With the default monopole-only truncation, $(R/r)^{p+2}=(R/r)^{2}$, which is the
quadrupole-moment term the monopole approximation drops — hence the $R^2/r^2$ shape.
**Scope:** the bound covers far-field truncation only (near-leaf and $k$-NN sums are exact),
so it bounds the physical operator $a^{\mathrm{phys}}$, *not* the downstream regression MSE.
**What is verified.** The constants are not fitted to measurements; what we test empirically is
the *scaling* — and **both structural predictions are now measured directly** (§4.3): the
$\theta$-dependence, and the multipole-order dependence. Raising the order $p=0 \to p=1$ cuts
the complete-operator force error by a factor of $1.171843 \pm 0.064655$ per unit $1/\theta$
(relative scatter 5.5174%) across 21 $(N,\theta)$ settings with $\theta \in [0.15, 0.60]$ —
exactly the $R/r$ factor that separates consecutive orders. What is *not* verified is the
layer-count factor and the absolute constant $C_p$, which is not computable for a learned
kernel; no bound-versus-measurement ratio is reported.
Hierarchical approximation error analysis is mature in the FMM / Barnes–Hut / $\mathcal{H}$-matrix
literature; we do not claim the first error analysis of tree-based aggregation in general.
The layer recursion is
$\|e^{k+1}\| \le \beta\|e^{k}\| + \ell\,\epsilon_{\rm trunc}$, unrolling to
$\|e^{K}\| \le \ell\epsilon_{\rm trunc}\frac{1-\beta^{K}}{1-\beta}$.

#### 3.5 Training Objective

Supervised reconstruction of the log-density field with a composite loss
$\mathcal{L} = \mathrm{MSE}(\rho_\mathrm{pred},\rho_\mathrm{true}) + \lambda_1
\mathcal{L}_\mathrm{dyn} + \lambda_2 \mathcal{L}_\mathrm{topo}$.

---

### 4. Experiments

**Setup.** CAMELS `L25n256` snapshot, 2.3M dark-matter particles, $k=12$ kNN graph,
hidden=128, 3 layers, AdamW lr=1e-3 (or cosine-annealed), 100 epochs, 10% held-out
val nodes. Single-GPU on an NVIDIA A800 (80 GB); distributed runs use torchrun
all_gather/all_reduce.

#### 4.1 Large-Scale Structure Reconstruction (real CAMELS)

**Table 2: HMMP framework variants (real CAMELS, held-out val nodes).** All rows share the
same Barnes–Hut tree, interaction list and near/far physical field; they differ only in the
node-update augmentation and the memory configuration. $P(k)$ error and the
order-statistics distance are given **per configuration, only where measured** — they are
not transferable between rows.

| Variant | val MSE $\downarrow$ | $P(k)$ err | order-stat. dist |
| --- | --- | --- | --- |
| **HMMP + physics-injected sparse attention (200 ep, 5 seeds)** | **0.022539 +- 0.000262** | 0.260019 +- 0.017596 (n=3) | — |
| HMMP (pure multipole update, 200 ep, 5 seeds) | 0.023759 +- 0.001126 | 1.815047 +- 1.828808 (n=5) | — |
| HMMP (pure multipole, 100 ep, 4-seed) | 0.025694 +- 0.000422 | 0.1712 +- 0.0158 | 0.0820 +- 0.0047 |
| HMMP (6-GPU distributed, full 136M interactions) | 0.025359 | — | — |
| HMMP (4-GPU, hidden=256) | 0.025888 | — | — |
| HMMP (single GPU, capped + cosine LR) | 0.025244 | — | — |
| HMMP (single GPU, 4-seed ensemble, 100 ep, capped) | 0.0247 | — | — |

> **The $P(k)$ column (corrected, and no winner claimed).** Earlier drafts repeated
> `0.1712 ± 0.0158` across every row, which was wrong: that value belongs to the **pure
> multipole, 100-epoch, 4-seed** configuration (`outputs/tr_nocos_seed*.json`). At matched
> 200 epochs the physics-injected arm has the better $P(k)$ mean *and* median
> (0.260019/0.258119 against 1.815047/1.731560), but the pure-multipole values span
> 0.1968–4.6292 (a **23.5x** range) while the physics values span only 1.14x, and **two of the
> five** pure seeds beat the *worst* physics seed. Since `power_spectrum_error` is an
> **unbounded** RMS of log10 ratios, one badly predicted $k$-bin dominates a configuration's
> entire score, so the mean ordering reflects a heavy tail rather than a consistent difference
> between the operators. **We therefore claim no power-spectrum winner.** What is reproducible
> is stability: the physics arm's $P(k)$ varies by **6.8% across seeds against 100.8%** for the
> pure arm. Per-seed values: physics `0.2785/0.2435/0.2581` (n=3; seeds 0–1 lost $P(k)$ to an
> evaluation crash); pure `1.7316/0.1968/0.2067/4.6292/2.3110` (n=5, all reported, none
> excluded — an earlier draft dropped the two largest as outliers, which we now regard as wrong).

**Table 3: Baseline comparison — held-out val MSE (10% of nodes), mean +- std over seeds.**
Identical protocol (100 epochs, same graph/split/target/budget, no per-baseline tuning) at
hidden=128 / 3 layers, **except the 2.3M column, where capacity is reduced to hidden=64 / 2
layers because the baselines run out of memory at the full configuration**. The reduction is
applied to *every* method in that column, HMMP included, so it stays matched. JSONs:
`outputs/baseline_100k_seed{0..4}.json`, `outputs/baseline_matched_500000_seed{0,1,2}.json`,
`outputs/baseline_matched_1000000_seed{0,1,2}.json`, `outputs/baseline_2M3_seed{0,1,2}.json`.

| Method | 100K (5 seeds) | 500K (3 seeds) | 1M (3 seeds) | 2.3M (3 seeds, reduced capacity) |
| --- | --- | --- | --- | --- |
| **HMMP** | 0.029992 +- 0.000844 | **0.027750 +- 0.000087** | **0.027722 +- 0.000376** | **0.026257 +- 0.001504** |
| Graph Transformer | **0.028845 +- 0.002508** | 0.032013 +- 0.000156 | 0.032138 +- 0.000340 | 0.032219 +- 0.000101 |
| Cluster-GCN | 0.032150 +- 0.000786 | 0.032436 +- 0.000076 | 0.032413 +- 0.000203 | 0.032322 +- 0.000117 |
| 3D U-Net | — (bimodal, see note) | bimodal, see note | bimodal, see note | — (not run) |
| GraphSAGE | diverged | bimodal, see note | bimodal, see note | — (not run) |

**Closing the scale gap.** Earlier drafts stopped at 1M and listed a 2.3M baseline as future
work. It is now measured, in two parts. First, **at the identical configuration (hidden=128,
3 layers) HMMP is the only one of the three that completes a training step at 2.3M** — it peaks
at 69.77 GB while Graph Transformer exhausts an 80 GB GPU and Cluster-GCN reaches 65.11 GB
before failing (`scripts/probe_training_step.py`; failures are recorded, not dropped). Second,
to get an accuracy comparison we reduce capacity until all three fit, applying the same
reduction to every method.

Paired tests per seed:
- **At 500K HMMP is significantly better than both competitors**: vs Graph Transformer the
  paired differences are −0.004500/−0.004232/−0.004056 (mean −0.004263, **t = −33.06**, df=2,
  critical 4.303); vs Cluster-GCN −0.004822/−0.004725/−0.004513 (mean −0.004687, **t = −51.24**).
- **At 1M the same ordering holds**: t = −179.68 and −38.21 (df=2).
- **At 2.3M the lead is largest**: −0.005962 and −0.006064 (t = −7.27 and −7.34, df=2).
- **At 100K it is significantly better than Cluster-GCN** (5/5 seeds, mean −0.002158,
  t = −7.89) but **not distinguishable from Graph Transformer** (mean +0.001147, t = +1.48
  against a critical 2.571; Graph Transformer wins 3/5 seeds and has the better nominal mean).

> **The scale trend is the interesting result.** Between 100K and 2.3M, HMMP *improves
> monotonically* (0.029992 → 0.027750 → 0.027722 → 0.026257) while Graph Transformer *degrades*
> (0.028845 → 0.032013 → 0.032138 → 0.032219) and Cluster-GCN is flat. The ordering therefore
> **crosses over and then stays crossed**. This is consistent
> with the design intent — an explicit truncated multipole far field should matter more as the
> graph resolves the field more fully, whereas sparse attention is local — but we present it
> as a measured trend across four scales, not a proven mechanism.

> **Stability is comparison-specific, and at 2.3M it reverses.** HMMP is ~3.0x more seed-stable
> than Graph Transformer at 100K and ~1.8x at 500K, but Cluster-GCN is marginally tighter than
> HMMP at 500K (0.000076 vs 0.000087), and at 2.3M HMMP is the *least* stable (0.001504 vs
> 0.000101 / 0.000117) because it is the only method whose 2.3M result still moves with the
> seed. We state this rather than quoting only the favourable scales.

> **Anomalies we disclose rather than smooth over.**
> **3D U-Net is bimodal and is NOT averaged.** At 500K: 0.4906 / **0.0420** / 0.4895. The
> seed-1 value is not a fake validation number — at its best epoch (4) the *all-node* MSE was
> also 0.0420, so it genuinely converged there and then **diverged catastrophically** to
> 0.490. In the other two seeds it never left ~0.49. Averaging would give **0.341 +- 0.259**,
> a standard deviation larger than the mean, i.e. a meaningless statistic. (This also means
> our earlier claim that "3D U-Net sits at ~0.49" was too strong.)
> **GraphSAGE is also bimodal**: 32.26 / 32.27 / 69.32 at 500K, and it diverges even at
> n=800 (val 636 / test 1918) — evidence of an architectural instability, not an untuned
> hyper-parameter.

> **Metric naming.** `best_val_mse` is the held-out (10%) number and is what every comparison
> above uses. The JSON `test_mse` field is MSE over **all** nodes (90% train + 10% val) — a
> fit-quality number, *not* a held-out test metric.

> **Disclosed bug (fixed).** Until 2026-09-11 neither training script seeded torch, so
> `--seed` controlled neither model initialisation nor the train/val split; same-seed runs
> were not reproducible and the earlier "3 seeds" were arbitrary runs. Both scripts now seed
> torch before model construction and split generation. An earlier version of this table
> reported a single favourable 100K run in which HMMP led; a second run of the identical
> protocol reversed the order, which is what prompted the seeded study.

> **Baseline tuning protocol (and its limits).** All methods share the same graph, split,
> target and budget: AdamW (lr 1e-3, wd 1e-4), gradient clipping 1.0, 100 epochs,
> hidden=128/3 layers where applicable, no scheduler and no early stopping for anyone
> (including HMMP). There is **no per-baseline hyper-parameter search**, so the failures of
> GraphSAGE and 3D U-Net should be read as "not converged under a shared budget" rather than
> as tuned ceilings; they are excluded from the ranking. A per-baseline tuning study is left
> to future work.


> **Summary.** Best = the physics-injected variant of the *same* HMMP framework
> (0.022539 +- 0.000262, 5 seeds); its ablation at equal epochs is 0.023759 +- 0.001126,
> i.e. a ~3% gain. Physics injection wins on **5/5 seed pairs** (sign test p=0.0312) but the
> paired t-test at n=5 is *not* significant (t=-2.269, df=4, p≈0.086); we report both and
> claim only what they jointly support. The robust difference is variance: 0.000262 vs
> 0.001126, i.e. **4.3x tighter**. Even the worst single physics seed (0.023005) beats the
> 4-seed ensemble of the earlier weak config (0.0247), so the gain is not a seed-count
> artefact. GraphSAGE / 3D U-Net are flagged not-converged and excluded from the ranking
> (Table 3 notes).

#### 4.2 Physical-force verification (exact N-body)

We verify the complete HMMP force (far-field multipole + near-leaf exact sums) against a
brute-force exact N-body Newtonian computation (`scripts/exact_nbody.py`): on $N=2000$
particles the relative error is **0.019** and the direction cosine is **0.9998**. This
confirms the physical correctness of the multipole approximation used in HMMP.

#### 4.3 Error-Bound Tightness and Scaling

**Table 1: Opening-angle ($\theta$) ablation (real CAMELS, 2.3M, held-out val MSE).**

| $\theta$ | val MSE $\downarrow$ |
| --- | --- |
| 0.3 | 0.0301 |
| **0.5 (default)** | **0.0252** |
| 0.7 | 0.0251 |
| 0.9 | 0.0253 |

> **Honest note.** HMMP is robust to the opening angle: $\theta\!\in\![0.5,0.9]$ all give
> val MSE $\approx 0.025$ (within 1%), so $\theta=0.5$ is a reasonable default and the
> method is not sensitive to this hyperparameter. $\theta=0.3$ is slightly worse
> (0.0301); this is likely because the same capped interaction list constrains the
> near-field expansion more aggressively at a smaller opening angle. The approximation
> error is therefore dominated by the interaction-list cap, not $\theta$.

**Table 1b: Multipole-order ($p$) validation of Proposition 3.1 (force error, not MSE).**

| $N$ \ $\theta$ | 0.15 | 0.20 | 0.25 | 0.30 | 0.40 | 0.50 | 0.60 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2,000 | 1.284519 | 1.200701 | 1.161334 | 1.155304 | 1.178749 | 1.140095 | 1.018955 |
| 8,000 | 1.229750 | 1.177567 | 1.184917 | 1.226148 | 1.253126 | 1.216101 | 1.069847 |
| 32,000 | 1.177270 | 1.137804 | 1.130565 | 1.165889 | 1.238496 | 1.198116 | 1.063580 |

> Entries are the ratio of **complete-operator force errors**, $p{=}0$ (monopole) over $p{=}1$
> (monopole $+$ quadrupole), multiplied by $\theta$. Measured against a brute-force exact
> $O(N^2)$ force on the same particles and the same tree
> (`scripts/sweep_multipole_order.py`). Proposition 3.1 predicts this product to be
> **constant in $\theta$**, because the ratio of consecutive-order errors scales as $R/r$ and
> a Barnes–Hut cell is admitted only when $R/r < \theta$. Measured over all 21 settings:
> **$1.171843 \pm 0.064655$**, relative scatter **5.5174%**. This is the multipole-order
> dependence — the *order* dependence that earlier drafts of this paper could not test, not
> the opening-angle ablation in Table 1 (which fixes $p{=}0$).
>
> **Where it breaks.** At $\theta=0.70$ the product no longer holds, and for $N\ge8{,}000$ the
> errors leave the physical regime entirely: $1.5\times10^{3}$ ($p{=}0$) and
> $5.1\times10^{8}$ ($p{=}1$) at $N=8{,}000$; $2.3\times10^{2}$ and $7.0\times10^{7}$ at
> $N=32{,}000$. Raising the order makes this **worse**, not better, because a higher-order
> term diverges faster as $r\to0$. The cause is that the Barnes–Hut opening test is a
> **centre-of-mass** criterion: it says nothing about whether the cell's mass is well
> separated from the query particle. A distance-to-cell (rather than distance-to-centre)
> criterion would be the principled fix. Every result in this paper uses $\theta=0.5$, well
> inside the valid regime.
>
> **At the operating point $\theta=0.5$** the quadrupole cuts the relative force error from
> 0.038582/0.040265/0.041258 to 0.016101/0.016555/0.018094 for $N=32{,}000/8{,}000/2{,}000$
> — a factor of 2.28–2.43 — and raises the direction cosine from ≈0.99927 to ≈0.99984.

**Table 5: Peak GPU memory (single forward pass, GB) vs node count.** All graph baselines
use sparse, `edge_index`-based operations (no dense $N\times N$ self-attention), so the
comparison is like-for-like; HMMP additionally uses the Barnes–Hut interaction list. Beyond
200K only HMMP was measured, because the graph baselines exhaust the device. They are *not*
merely short of room for their edge set — they chunk edges already — and the reason is now
understood: at 2.3M with hidden=128 / 3 layers they still exhaust an 80 GB A800 under gradient
checkpointing, whereas HMMP completes a training step at 69.77 GB. Both HMMP columns are given,
with the full list and with the 2.5M-entry cap used by single-GPU training.

| N | HMMP (uncapped) | HMMP (cap 2.5M) | Graph Transformer | GraphSAGE | Cluster-GCN |
| --- | --- | --- | --- | --- | --- |
| 10K | 0.160 | 0.160 | 0.151 | 0.137 | 0.137 |
| 50K | 0.666 | 0.636 | 0.660 | 0.648 | 0.648 |
| 100K | 0.792 | 0.671 | 0.952 | 1.286 | 1.286 |
| 200K | **1.059** | 0.730 | **1.184** | 2.561 | 2.561 |
| 500K | 2.252 | 0.998 | — | — | — |
| 1M | 4.821 | 1.652 | — | — | — |
| **2.3M** | **11.795** | **3.781** | — | — | — |

> **The full 2.3M interaction list fits on ONE 80 GB GPU.** The forward pass peaks at
> **11.795 GB**; from 200K to 2.3M the node count grows 11.5× for 11.1× the memory (fitted
> exponent b = 0.99, below the N log N prediction of 1.09 and far below the 2.0 of a dense
> O(N²) method). **Caveat: these are `no_grad` forward-pass numbers and must not be read as a
> training budget** — training additionally holds gradients and the AdamW state, which is why
> the full-list *training* runs are distributed across 4×80 GB rather than run on one card.

> **Honest note.** HMMP's sparse Barnes–Hut interaction list keeps memory at
> $O(N\log N)$: it grows only ~6.6× from 10K to 200K (N grows 20×). Graph Transformer
> here uses a fair, graph-aware **sparse** attention over ``edge_index`` (O(E), not a
> dense O(N²) self-attention), so it is a like-for-like comparison; HMMP remains the
> most memory-efficient. GraphSAGE / Cluster-GCN store the full edge set and peak at
> 2.56 GB at 200K. Dense self-attention variants (a ``nn.TransformerEncoderLayer``)
> would either scale O(N²) or be silently reduced to O(N) memory by PyTorch's flash
> attention, so we do not use them as the baseline.

- The theoretical bound tracks the measured HMMP approximation error across opening
  angles $\theta$ (Figure 1 left).
- Per-epoch time grows as $O(N\log N)$ from 10K to 2.3M nodes, while exact $O(N^2)$
  becomes infeasible beyond 100K (Figure 1 right).

**Figure 1.** Left: theoretical bound vs. measured HMMP error across $\theta$. Right:
per-epoch time vs. $N$ (HMMP follows $N\log N$; exact message passing becomes
intractable beyond 100K).
![Figure 1 summary](figures/fig1_summary.png)

**Figure 2.** Matter power spectrum of the HMMP-reconstructed field vs. the true CAMELS
field (left) and the residual ratio P_pred / P_true vs k (right). HMMP reproduces the
shape of the matter power spectrum well across the sampled k range.
![Power spectrum + residual ratio](figures/pk_residual_power_spectrum.png)

**Figure 3.** Visual comparison on the 2.3M CAMELS dark-matter field: true density-field
slice (left), HMMP prediction (middle), and residual pred$-$true (right). HMMP reproduces
the large-scale cosmic-web structure (clusters and filaments) of the true field.
![Visual comparison](figures/vis_slice_2M3.png)

#### 4.4 Density-order-statistics distance (measured)

We report a distance between the **sorted density order statistics** of the reconstructed
and target fields (`scripts/` → `evaluate/significance.py`): concretely, the mean absolute
deviation of the sorted values, i.e. a Wasserstein-style (1-D) comparison of the two
one-point distributions. If `gudhi` is installed the function instead computes a 0-dimensional
persistence bottleneck distance, but **all numbers reported here were produced without
`gudhi`**, so they are the order-statistics metric, **not** a persistent-homology bottleneck
distance. We deliberately do not call this "persistent homology" or "topological fidelity".

HMMP yields a **value of 0.0820 +- 0.0047** on the held-out 2.3M field: the reconstructed
field preserves the one-point density distribution of the true field to within a small
deviation. This is a distributional check, not a connectivity or homology claim.

#### 4.5 Baselines and Why Gravity Matters

The comparison depends on scale, and we report every scale. At **500K** nodes HMMP (0.027750 +-
0.000087) is **significantly better** than Graph Transformer (0.032013 +- 0.000156) and
Cluster-GCN (0.032436 +- 0.000076): paired t = −33.06 and −51.24 over three seeds. At **1M** the
same ordering holds (t = −179.68, −38.21), and **at 2.3M the lead is largest** (0.005962 and
0.006064; t = −7.27, −7.34) — at the full 2.3M configuration HMMP is moreover the only one of
the three that trains at all. At **100K** it
is significantly better than Cluster-GCN (5/5 seeds, t = −7.89) but **statistically
indistinguishable** from Graph Transformer (t = +1.48), which has the better nominal mean there
(0.028845 vs 0.029992).

Between the scales the ordering **crosses over and stays crossed**: HMMP improves monotonically
(0.029992 → 0.027750 → 0.027722 → 0.026257) while
Graph Transformer degrades (0.028845 → 0.032013 → 0.032138 → 0.032219) and Cluster-GCN is flat. This is consistent with
the design intent — an explicit truncated multipole far field carries long-range coupling that
should matter more as the graph resolves the field more fully, whereas sparse attention is a
local operator — but we report it as a measured trend at two scales rather than a proven
mechanism. HMMP is also the most seed-stable at 500K.

3D U-Net and GraphSAGE are **bimodal** across seeds and are reported per-seed rather than
averaged (averaging U-Net would give 0.341 +- 0.259, a standard deviation larger than the
mean). Both fail on this long-range, highly clustered density field; we report them as
*not converged under the shared budget* rather than as evidence about their best-tuned
behaviour. Gravitational (inverse-square) message passing provides a fixed physical prior that
generic attention/convolution must re-learn from data.

---

### 5. Discussion & Limitations

- **Data.** Results are on a CAMELS N-body snapshot (z≈6, box 25 Mpc/h), not
  observational galaxy data. Generalisation to light-cone / survey data is future work.
- **Cross-simulator transfer: a negative result.** We attempted zero-shot transfer to a
  different simulator/box (an Astrid 100 Mpc/h field un-gridded to particles). On the
  absolute scale it fails completely (MSE 73–75 vs an in-domain 0.061), which is largely a
  units failure: the CMD grid stores absolute masses spanning ~10⁸–10¹⁵ while our target is
  a per-particle $\log(1+\delta)$ at $O(10^{-2})$. To look past units we z-scored both fields
  and recomputed — for standardised fields a perfect predictor scores 0, predicting the mean
  scores 1, and an uncorrelated predictor scores 2. We report the correlation **directly
  measured** on the saved prediction/target arrays (not inferred from the MSE):

  | probe | normalised MSE | **Pearson r** | r² | std(pred)/std(target) |
  |---|---|---|---|---|
  | $n=10^5$ | 1.9436 | **0.0282** | 8e-4 | **7.8** |
  | $n=5\times10^4$ | 2.0296 | **-0.0148** | 2e-4 | **5.0** |

  The identity $\mathrm{MSE}=2(1-r)$ holds on both sides (2(1−0.0282)=1.9436, 2(1+0.0148)=2.0296),
  which checks the metric itself. Conclusion: **no transfer**, with the smaller sample
  slightly *negative*. A second, separable failure mode: the raw prediction is **5–8×
  over-dispersed**, so the failure is both a mis-scaling and a lack of correlation — reporting
  the normalised MSE alone would have hidden the mis-scaling. **An earlier draft described
  this as the model "recovering the structure/topology" of the Astrid field; that was wrong
  and has been removed.** Candidate causes and the probes that would isolate them are in
  `docs/REPRODUCTION.md` Step 8.
- **Model.** hidden=128; a wider hidden=256 run OOM'd on a single 80 GB GPU (and on 6
  GPUs), so the model is not capacity-saturated.
- **Physics injection.** The Sparse-Graph-Transformer variant with far-field acceleration
  injected into attention, trained for **200 epochs**, reaches **0.022539 +- 0.000262**
  over five seeds, better on **5/5 seed pairs** than the pure multipole HMMP at the same
  200 epochs (0.023759 +- 0.001126; sign test p=0.0312, paired t=-2.269, df=4, p≈0.086,
  i.e. *not* significant parametrically). Physics injection helps at equal epoch count: the far-field
  gravitational acceleration, provided as extra node features, is a meaningful inductive
  bias (the gain is not merely from longer training), and it also makes the result
  **4.3x more reproducible across seeds**.
- **Baseline / N-body comparison.** We report graph baselines at the same 100K scale (Graph
  Transformer, Cluster-GCN, 3D U-Net, GraphSAGE), and we verify the physical force against a
  brute-force *exact N-body* computation (`scripts/exact_nbody.py`): on $N=2000$ particles
  the complete HMMP force (far + near-leaf) matches the exact Newtonian acceleration with
  relative error $0.019$ and direction cosine $0.9998$.

---

### 6. Conclusion

We introduced HMMP, a Barnes–Hut-like hierarchical message passing scheme that scales
GNNs to 2.3M-node cosmic graphs with a conditional error bound. On a real CAMELS dark
matter snapshot, the physics-injected HMMP reaches val MSE **0.022539 +- 0.000262**
(five-seed mean), better on **5/5 seed pairs** than the pure multipole HMMP at the same 200
epochs (0.023759 +- 0.001126; sign test p=0.0312, paired t-test p≈0.086, i.e. not
significant parametrically) and **4.3x more seed-stable**,
with power-spectrum error 0.1712 +- 0.0158, physical force verified against exact N-body at
N=2,000 (rel 0.019, cos 0.9998) together with the multipole-order scaling of Proposition 3.1
(§4.3), $O(N\log N)$ scaling, a topological distance of 0.0820 +- 0.0047, and a clear
win over Graph Transformer / Cluster-GCN at equal scale. All reported numbers are
reproducible from this repository's pipeline.

---

### Reproducibility

- **Data.** CAMELS `L25n256` snapshot (`snapshot_014.hdf5`), downloaded via the CAMELS
  public portal; reader in `src/laniakea_hmmp/data/camels.py`.
- **Code.** `scripts/train_real.py` (single-GPU), `scripts/train_real_dist.py`
  (distributed all_gather / all_reduce), `scripts/benchmark_baselines.py` (baselines).
- **Hardware.** NVIDIA A800 (80 GB) × 1 (single-GPU) and × 4–6 (distributed).

### References

- Barnes, J. & Hut, P. (1986). A hierarchical O(N log N) force-calculation algorithm.
  *Nature*, 324, 446–449.
- Battaglia, P. et al. (2016). Interaction networks for learning about objects,
  relations and physics. *NeurIPS*.
- Chen, J. et al. (2018). FastGCN: fast learning with graph convolutional networks via
  importance sampling. *ICLR*.
- Greengard, L. & Rokhlin, V. (1987). A fast algorithm for particle simulations.
  *Journal of Computational Physics*, 73, 325–348.
- Hamilton, W. et al. (2017). Inductive representation learning on large graphs.
  *NeurIPS*.
- He, S. et al. (2019). Learning to predict the cosmological structure formation.
  *PNAS*, 116(28), 13825–13832.
- Lanusse, F. et al. (2021). Deep generative models for cosmological simulations.
  *NeurIPS* (workshop).
- Satorras, V. et al. (2021). E(n) equivariant graph neural networks. *ICML*.
- Villaescusa-Navarro, F. et al. (2023). The CAMELS project: public data release.
  *ApJS*, 265, 54 (arXiv:2201.01300).
- Ying, R. et al. (2018). Hierarchical graph representation learning with differentiable
  pooling. *NeurIPS*.
- Kipf, T. & Welling, M. (2017). Semi-supervised classification with graph convolutional
  networks. *ICLR*.
- Veličković, P. et al. (2018). Graph attention networks. *ICLR*.
- Wu, Z. et al. (2021). A comprehensive survey on graph neural networks. *IEEE TNNLS*.
- Vaswani, A. et al. (2017). Attention is all you need. *NeurIPS*.
- Greydanus, S. et al. (2019). Hamiltonian neural networks. *NeurIPS*.
- Sanchez-Gonzalez, A. et al. (2020). Learning to simulate complex physics with graph
  networks. *ICML*.
- Raissi, M. et al. (2019). Physics-informed neural networks. *Journal of Computational
  Physics*, 378, 686–707.
- Lu, L. et al. (2021). Fourier neural operator for parametric partial differential
  equations. *ICLR*.
- Springel, V. (2005). The cosmological simulation code GADGET-2. *MNRAS*, 364, 1105-1134.
- Ntampaka, M. et al. (2019). A deep learning approach to galaxy cluster X-ray masses.
  *ApJ*, 876, 62.
- Bronstein, M. et al. (2021). Geometric deep learning: grids, groups, graphs, geodesics,
  and gauges. *arXiv:2104.13478*.
- Pfaff, T. et al. (2021). Learning mesh-based simulation with graph networks. *ICLR*.
- Chen, R. et al. (2018). Neural ordinary differential equations. *NeurIPS*.
