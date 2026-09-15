# Laniakea-HMMP

**Differentiable Barnes–Hut Gravity: A Provable Second-Derivative Error Bound, and Its Validation at 16.7 Million Particles**

This repository contains the reference implementation and reproduction scripts for **Laniakea-HMMP**, a differentiable Barnes–Hut operator for cosmological N-body gravity. The operator replaces dense pairwise neighbour aggregation with an explicit near/far decomposition — exact near-leaf sums plus a truncated multipole far field over an octree, with the interaction list cached across epochs — reducing message-passing cost from O(N²) to O(N log N) while staying fully differentiable, and it comes with a stated remainder bound on the far-field truncation (Proposition 3.1).

> **Reproducibility note.** Every number reported in the paper and below is produced by a
> script in this repository and is traceable to a committed artifact; `docs/PROVENANCE.md`
> maps each one to the script and output file that produced it. Negative results are
> reported as they were measured rather than omitted — including three defects found in our
> own code, one of which (**D8**: the octree's recorded cell centres were offset by a full
> cell side) had been producing spurious blow-ups at large opening angles and is the reason
> earlier drafts carried a "failure mode" section that no longer exists. Correcting it is
> worth **11–33×** in accuracy at fixed $\theta$ and costs nothing.

> **Withdrawn experiments (target leak).** An earlier version of this work also reported a
> downstream **density-reconstruction** application — per-particle log-density regression
> against graph baselines. **That entire application has been withdrawn from the paper.** The
> cause is a target leak in the feature construction: the first node feature was
> **bit-identical to the regression target**, and the second was a **global constant**
> broadcast to every node, so every model in that comparison sat at or near the
> predict-the-mean floor and the differences between them measured almost nothing. The defect
> is documented in `docs/PROVENANCE.md` and in the "Disclosed defects and provenance"
> appendix of `paper.tex`. **A later measurement makes the reason stronger than a leak** (defect
> D1c there): the target is a deterministic function of the particles' *positions*, so the
> Bayes-optimal MSE of that regression is **0**, not the $\sim0.032$ constant-mean floor the
> comparison used — a position-only $k$-nearest-neighbour smoother that trains nothing reaches
> $2.6\times10^{-4}$, $58\times$ better than the best operator run. The regression target is a
> deterministic function of the input positions, which makes this benchmark ill-posed for a meaningful
> comparison, and therefore not merely a leak. **Nothing reported below depends on
> it**: the operator experiments take only **positions and masses** as input, and their ground
> truth is the brute-force $O(N^2)$ sum itself, not a learned or simulated target.

---

## Status

| Component | Status |
|---|---|
| Barnes–Hut octree + multipole moments (vectorised bottom-up) | ✅ implemented, unit tested |
| Sparse far-field interaction list (O(N log N) memory) | ✅ implemented, unit tested |
| Near-leaf direct sums (closes the middle-distance gap) | ✅ implemented, unit tested |
| Gravitational message function | ✅ implemented, unit tested |
| HMMP operator (near + far field) | ✅ implemented, tests passing |
| Quadrupole far-field term | ✅ implemented, **corrected**, pinned by `tests/test_quadrupole_physics.py` |
| **Complete operator vs brute-force exact N-body force** | ✅ **global rel = 0.001996, cos = 0.999998** at N = 2,000, post-D8 (`scripts/exact_nbody.py --opening-mode com`) |
| **Multipole-order validation of Proposition 3.1** | ✅ **ratio·θ = 2.374879 ± 0.117030**, scatter **4.93%**, over 21 settings, post-D8 (`scripts/sweep_multipole_order.py --opening-mode com`) |
| Opening-angle sweep (monopole only) | ✅ measured (`scripts/scaling.py`) |
| Forward-pass time and peak-memory scaling | ✅ measured to 2.3M (`scripts/scaling.py`, `scripts/benchmark_memory.py`) |
| CAMELS real-data adapter (GADGET/HDF5) | ✅ implemented, unit tested |
| Node-sharded multi-GPU forward (`forward_node_range`) | ✅ verified shard == full on CPU |
| Baselines (Graph Transformer, 3D U-Net, GraphSAGE, Cluster-GCN) | ⚠️ implemented, but the comparison that used them is withdrawn (target leak, above) |
| Losses (MSE / dynamics / topological) | ✅ implemented |
| Power spectrum / topological / permutation metrics | ✅ implemented |
| Synthetic + public data adapters (incl. Laniakea galaxy fetch) | ✅ implemented |
| **2.3M-particle forward pass on a single A800** | ✅ **done** — peak CUDA **11794.97 MB** uncapped, **3780.78 MB** capped |

> All reported operator numbers are measured on the real CAMELS `L25n256` dark-matter
> snapshot (`snapshot_014.hdf5`, Planck-like cosmology, box 25 Mpc/h, $z\approx6$) and
> rescaled to physical units. The bundled synthetic generator remains for smoke tests and
> ablations only.

---

## Motivation

Classical N-body simulations reconstruct cosmic structure but pay O(N²) force-computation cost and carry systematically known approximations (force softening, finite time-stepping). Laniakea-HMMP replaces the pairwise force sum with a *differentiable* Barnes–Hut multipole expansion whose truncation error is bounded, so that a downstream surrogate can inherit a field whose error is stated rather than merely observed to be small.

Two core ideas:

1. **Multipole acceleration, but differentiable.** The far-field contribution is a truncated multipole message from octree cell centres, computed with differentiable tensor operations. The tree *structure* is fixed geometry and carries no gradient; the moments do.
2. **A conditional error bound.** Proposition 3.1 bounds the multipole-vs-exact operator gap, and its *order* dependence — not merely its existence — is verified empirically (`scripts/sweep_multipole_order.py`).

---

## The far field: sparse interaction list + near-leaf sums

The HMMP far field is the non-trivial part. Rather than a dense `(N, K)` matrix
(which at 2.3M nodes would be ~5.5 TB and OOM), it uses:

- **A vectorised Barnes–Hut interaction list** (`barnes_hut.py::build_interaction_list`),
  which descends the octree once and returns, for each node:
  - `(far_src, far_cell)` — cells satisfying the opening criterion `size/dist < theta`
    (approximated by their multipole), and
  - `(near_leaf_src, near_leaf_cell)` — leaf cells that do *not* open (summed exactly).
- **Near-leaf direct sums** (`hmmp.py::near_leaf_acceleration`): the exact
  contribution of the near leaves, closing the "middle-distance" gap a naive split
  leaves half-open.

Every node–neighbourhood interaction is therefore either a far-field multipole or a
near-leaf direct sum — nothing is dropped. The whole thing is O(N log N) in memory
and uses bounded batches to keep the transient tensor small.

The operator's physical field is the sum of three terms,
`a_phys = a_graph + a_leaf + a_far`, of which the first two — a *k*-NN edge sum and the
exact near-leaf direct sums — are computed exactly, so that **only `a_far` carries
truncation error**. That is the decomposition Proposition 3.1 bounds.

**Measured on a 30k-node synthetic graph (CPU, θ=0.5), reproduced with
`python scripts/benchmark_farfield.py`:**

| Quantity | Sparse far field | Dense `(N,K)` (old — **not a correctness reference**) |
|---|---|---|
| Interaction entries | 2,590,043 (**1.26%** of dense) | 206,280,000 |
| Far-field time | 0.221 s | 10.820 s (**~49× slower**) |

The **entry count is the deterministic result** and reproduces exactly on every run; it is what
lets 2.3M nodes fit instead of exhausting memory. The two timings are wall-clock on one CPU-only
run and move by tens of percent between runs, so treat the *ratio* as indicative and the entry
count as the claim.

One caveat about that table, so it is not misread: the script also prints
`sparse vs dense agreement: mean rel diff = 0.7260`. The "dense" column is a **legacy comparator
kept only to size the memory/time argument**, not a correctness reference — it applies the
opening test differently, so the two fields are not expected to agree. The accuracy reference is
the brute-force exact N-body comparison in Verification 1 below, not this table.

The default far field uses a **single-pole** (monopole) multipole, $p=0$. The quadrupole
term is off by default (`--quadrupole` to enable). A previously-coded quadrupole term was
**wrong**: it used the wrong radial power ($1/r^{3}$ instead of $1/r^{4}$), dropped the
$(D\hat r)$ term, and applied the untraced second moment rather than the traceless
quadrupole tensor, so it *inflated* the far field (~20× error, worse than the monopole
alone) instead of refining it. That term has since been **corrected** in
`src/laniakea_hmmp/models/hmmp.py` and is now pinned against the analytic two-mass
expansion by `tests/test_quadrupole_physics.py` — including the exact increment identity
`Δa = −6 m d² / R⁴`, which the old code missed by a factor of ~4000. The corrected term is
exercised by the multipole-order study `scripts/sweep_multipole_order.py`; **no other
result in this repository uses it**.

---

## Verification 1 — agreement with brute-force exact N-body forces

The complete operator (exact near-leaf sums **plus** the truncated monopole far field) is
compared against the brute-force exact Newtonian acceleration at $N=2{,}000$, $\theta=0.5$,
softening $\epsilon=10^{-4}$ (`scripts/exact_nbody.py`):

| Quantity | Value |
|---|---|
| **Global relative force error** | **0.001996** |
| **Direction cosine** | **0.999998** |
| Exact O(N²) sum (s) | 0.0795 |
| Barnes–Hut operator (s) | 0.0758 |

**What this does and does not establish.** It is a *small-scale* check: at $N=2{,}000$ the
octree is shallow and few far cells are ever admitted, so it shows the near/far split
reconstructs the force correctly at that depth. It does **not** show that the operator
attains 0.2% accuracy at $N=2.3$M, and no such claim is made. Note also that **at $N=2{,}000$
the tree is not yet paying for itself** (0.0758 s against 0.0795 s for the direct sum on one CPU
core): Barnes–Hut buys asymptotic scaling, not small-$N$ speed, and the paper reads this as
"no advantage yet" rather than as a measured ratio, since single-run wall-clock on a shared machine
carries tens of percent of noise.

> **Correction (2026-09-15).** This table previously carried the **pre-D8** direction cosine and the
> pre-D8 timing pair — i.e. it mixed a post-D8 force error with a pre-D8 cosine *in adjacent rows of
> the same table*, and it contradicted the Status table above. All four rows now quote `paper.tex`
> (Table 1 and §4.1). The two stale values had been exempted from the number-sync check in
> `scripts/_check_md.py` under the reason "the paper prints the relative force error for the same run
> and does not print the cosine" — **that reason was false**: the paper prints the cosine, and prints a
> different one. The exemption has been removed, and the superseded digits are deliberately **not**
> reproduced in this file (they remain recoverable from `git log -p README.md`), so that the checker
> keeps its guarantee: every high-precision number here is either in the paper, or exempted by a reason
> that has been verified against the paper.

**A second pair of numbers, on a different footing.** At the same $N$ and $\theta$ the
monopole **far field alone** has mean per-particle relative error **0.041258** and mean
cosine **0.999254**. These come from a **different script** and use a **different error
definition** (a global norm ratio for the complete operator versus a per-particle mean for
the far field), so they are indicative rather than a like-for-like ablation. They are quoted
for one narrow point only: the exact near-leaf contribution, not the multipole order, is
what dominates the remaining error at shallow tree depth.

---

## Verification 2 — multipole-order validation of Proposition 3.1

This is the direct test of the bound's *structure*, as opposed to its existence. Raising the
multipole order by one multiplies the truncation error by $R/r$, and because a Barnes–Hut
cell is admitted only when $R/r<\theta$, the ratio of consecutive-order errors must be
proportional to $1/\theta$. Measured on the **complete** operator against brute-force exact
N-body forces on the same particles and the same tree
(`scripts/sweep_multipole_order.py`):

| $\theta$ | 0.15 | 0.20 | 0.25 | 0.30 | 0.40 | 0.50 | 0.60 |
|---|---|---|---|---|---|---|---|
| N = 2,000 | 2.943519 | 2.843971 | 2.783794 | 2.565689 | 2.412688 | 2.247272 | 2.297805 |
| N = 8,000 | 2.161378 | 2.142369 | 2.118240 | 2.174436 | 2.238519 | 2.219304 | 2.225078 |
| N = 32,000 | 2.588901 | 2.445087 | 2.303131 | 2.315238 | 2.355897 | 2.280362 | 2.209595 |

Entries are the measured ratio of **complete-operator** force errors, $p{=}0$ (monopole)
over $p{=}1$ (monopole $+$ quadrupole), **multiplied by $\theta$**. Proposition 3.1 predicts
this product to be constant in $\theta$. Over all **21** settings
($N\in\{2{,}000,\,8{,}000,\,32{,}000\}$, $\theta\in[0.15,0.60]$) it is:

**ratio × θ = 2.374879 ± 0.117030**, a relative scatter of **4.93%**. (The pre-D8 octree gave
**1.171830** on the same grid — see the D8 section below.)

This is the multipole-order dependence that earlier drafts listed as unverified. What is
*not* verified is the layer-count factor $(1-\beta^{K})/(1-\beta)$ and the absolute constant
$C_p$, which is not computable for a learned kernel; no bound-versus-measurement ratio is
reported.

**At the operating point $\theta=0.5$**, the quadrupole cuts the relative force error from
**0.038582 / 0.040265 / 0.041258** to **0.016101 / 0.016555 / 0.018094** for
$N=32{,}000/8{,}000/2{,}000$ — a factor of **2.28–2.43** — and raises the direction cosine
from **≈0.99927** to **≈0.99984**.

---

## Defect D8 — the failure mode that was withdrawn, because it was a bug

Earlier drafts of this README reported that the **centre-of-mass** opening criterion collapses at
$\theta=0.70$, with force errors reaching $1.5\times10^3$ ($p{=}0$) and $5.1\times10^8$ ($p{=}1$)
and multipole order making the failure *worse*. **That was defect D8, not a property of Barnes–Hut,
and it is withdrawn.**

The recorded centre of every non-root cell was offset from its own contents by a full cell side: the
subdivision stepped by $s/2$ where an octant centre sits at $s/4$. On three point sets,
**97–99% of cells had member particles outside $[\text{centre} \pm \text{size}/2]$**, with a
worst-case offset of exactly $2.0$ half-sides. Both *geometric* acceptance tests (`center`,
`surface`) measure distance to that point, so both were corrupted; the multipole moments are computed
from particle membership and were never affected, which is why the `com` test — the published
criterion — looked healthy throughout. Callers also centred the root on the positional *mean* while
sizing it by the maximum *span*, so on a non-uniform cloud particles escaped the root box itself.

**Fixing it is worth 11–33×, at no cost:**

| Measurement (synthetic lognormal) | pre-D8 | post-D8 | factor |
|---|---|---|---|
| exact N-body, $N=2{,}000$, $\theta=0.5$ | 0.021419 | **0.001996** | 10.7× |
| sampled $N=10^{5}$, $p{=}0$: force / tidal | 4.09e-2 / 1.20e-1 | **3.77e-3 / 7.90e-3** | 10.9× / 15.2× |
| sampled $N=10^{5}$, $p{=}1$: force / tidal | 1.66e-2 / 8.46e-2 | **7.36e-4 / 2.59e-3** | 22.5× / 32.7× |
| order-shift constant over 21 cells | 1.171830 | **2.374879** | — |
| adjoint-gradient failures at $\theta=0.70$ | 5/15 | **0/12** | — |

`BarnesHutTree` now derives a bounding-box root and uses octant centres; `legacy_geometry=True`
reproduces the old behaviour so pre-fix artifacts stay interpretable. The invariant is asserted in
`tests/test_cell_geometry.py`, which also asserts that the legacy path still *reproduces* the defect.
Full record: `PROVENANCE.md` §3.5.

**What is post-D8, and what is not.** Nearly everything, and the paper says so table by table. The
sampled validation (`docs/provenance/sampled_validation/exact_sampled_fixed_*`, with the superseded
pre-fix files kept beside them), the per-interaction bound verification
(`docs/provenance/artifacts/bound_f64_*`), the eigenvalue metrics of the paper's `tab:eigen`
("recomputed with the post-defect-D8 tree") and the capped memory series at 16.7M
(`docs/provenance/artifacts/memory_postd8_capped_16M7.json`) are all post-fix.
**The exception is the two cost tables:** the 2.3M peak-memory and forward-pass-time series resolve
to `outputs/memory_hmmp_2M3_*.json` and `outputs/scaling.json`, which carry no post-D8 marker and
are not part of this release, so a reader cannot check their post-fix status here. The geometry
correction changes the tree, so both will move. `docs/PROVENANCE.md` §3.5 tracks them.

---

## The second-derivative error law

Proposition 3.1 bounds the **force** remainder. The object a tidal-field or adjoint application
consumes is the **second** derivative, and the same expansion can be bounded one order up. The exact
per-order constants — derived from the coincident-point reproducing kernel and verified to `2.8e-7`
by finite differences for `l <= 12` — are

```
|grad   (r^{-(l+1)} F_l)|   <= mu_l     ||F_l||,   mu_l     = (2l+1) sqrt(l+1)
|grad^2 (r^{-(l+1)} F_l)|_F <= Lambda_l ||F_l||,   Lambda_l = (2l+1) sqrt((l+1)(l+2)(2l+3))
```

so the cell bound is Dehnen-shaped but one derivative higher: the same order factor `t^{L+1}`, one
extra power of `1/r`, and a higher-order pole in `1/(1-t)`.

**The naive constants are wrong.** `(l+1)(l+2)` is not the operator norm, and
`sqrt(3/2)(l+1)(l+2)` is only the maximum over the *zonal* harmonic. Using it made the "bound" come
out `0.60`–`0.74x` **below** the measured remainder — a lower bound in disguise. Do not reintroduce
it; see `PROVENANCE.md` §5, item F6.

Two measured facts about what the bound can do:

| | result |
|---|---|
| **Validity** | no violation over 3 aspects x 2 orders x 10 radii x 32 directions x 3 seeds |
| **Looseness** | `11.5x` (cube, `l<=0`) to `48.5x` (slab 1/8, `l<=2`) using exact harmonic norms |
| **Don't use the extent-only form** | `M a^l` for the moments gives `145x`–`5479x`, and the looseness *grows with `r`* because a symmetric cell has vanishing odd moments that the extent cannot see |
| **Geometry** | the criterion bounds `R/r`; the bound needs `a/r` where `a` is the COM-to-farthest-particle distance. `a/R` is `0.693`–`0.837` for uniform cells and reaches `sqrt(3)=1.732` for a corner-concentrated one, so `theta` alone is not a fixed error bound |
| **At scale (2.3M, the published draw)** | **`0` violations on `2048` sampled query nodes of CAMELS `L25n256` at `2.3M`**, over the `1,643,251` far interactions the tree actually admits (`theta=0.5`, `com` criterion, `a/r <= 0.563`, `a/size <= 1.245`): looseness median `426x`, tightest `30x`, worst `2534x` |
| **Hardened: six runs, not one draw** | the per-node remainder is heavy-tailed, so one draw of 2048 nodes is a statement about that draw. Repeated in float64 under **all three** acceptance criteria and **five** independent query sets: **six runs, `12,288` sampled nodes, `0` violations in every one**, tightest ratio anywhere `20.5`, median looseness `407`–`513x`, geometry premises `a/r <= 0.750`, `a/size <= 1.245` |
| **At the title scale (16.7M)** | the same test on the **entire 16.7M snapshot**, deliberately the same `N` as the operator validation: `3,927,827` cells, `1,060,190` far interactions, `1,024` query nodes, **`0` violations**, looseness median `436x` (tightest `28.3x`, worst `3671x`), `a/r <= 0.578`, `a/size <= 1.274`. **The bound is verified at the scale in the paper's title, not only at the scale of its tables** |
| **The looseness chain** | `186x` (4k) → `306x` (20k) → `426x` (2.3M) → `436x` (16.7M): it grows with scale and **appears to be saturating**, which is the signature of a bound whose exponent is right — a bound with the wrong power of `r` would drift without limit. Quote it per dataset |
| **Measure the remainder in float64** | the *same* 2.3M run in float32 reports **2 violations** and `32.6x` looseness. The remainder is a difference of two gradient sums whose norms are `~1e4` times the difference, so float32 inflates it `13.9x` at the median — understating the looseness *and* inventing violations. Bound-side quantities agree to 6 significant figures between the two dtypes; `tail_share` is bit-identical |

```bash
python scripts/_hessian_constant.py       # the constants, vs finite differences
python scripts/error_law_bound.py         # the bound vs the measured single-cell remainder
python scripts/error_law_bound_sampled.py --npz <npz> --l-max 2 --opening-mode com \
    --device cuda --field-dtype float64   # the at-scale verification (float64 is not optional)
```

### Self-certification: the operator's own error bar

A bound certifies but does not predict; a brute-force reference predicts but costs `O(QN)`. The
operator offers a third route: evaluate the **same** operator at two accuracy levels and subtract.
The difference is the hierarchical surplus, and to leading order it *is* the omitted term.

| family | result |
|---|---|
| **order** refinement (list fixed) | `abs(err)/abs(surplus)` median `1.008` (range `1.000`–`1.803`), sign alignment median `0.998`, extrapolation gain median `1.24x` |
| **angle** refinement (shipped operator, `theta` ladder) | **does not work**: the reported bar **underestimates** the true error by `1.57x`–`9.42x` (median `3.43x`, worst `9.42x`), direction alignment `~0.0`, gain `0.97x` (range `0.18`–`1.35`) |

The angle family fails because refining `theta` re-sorts the interaction list, so consecutive levels
differ by a changed partition rather than by one term of one series: the signed ratio flips sign
between steps and no geometric factor exists to project with. A bar that is too small is worse than
no bar. The iterator is implemented in `src/laniakea_hmmp/models/selfcertify.py` against the
order-general interface; the shipped operator still only supports `l <= 2`.

```bash
python scripts/selfcertify_surplus.py     # order family: works
python scripts/selfcertify_operator.py    # angle family: measured failure, kept on the record
```

**One sign is load-bearing.** The ratio of successive surpluses must be *signed and projected* on the
surplus. A ratio of magnitudes cannot tell a converging series from an alternating one; using the
magnitude anti-corrected the extrapolation and reported a gain *below* one (median `0.76x`) purely
from that.

## Cost

### Forward-pass time

Measured at a fixed configuration over $N=1000\to20{,}000$ (`scripts/scaling.py`):

| N | HMMP time (s) | ratio vs N = 1000 |
|---|---|---|
| 1,000 | 0.205239 | 1.000000 |
| 3,000 | 0.611391 | 2.978921 |
| 10,000 | 2.169025 | 10.568291 |
| 20,000 | 4.155135 | 20.245353 |

Over a 20× range in $N$ the operator's forward-pass time grows **20.245353×**, far below the
400× an O(N²) method would need, and bracketed by O(N) (20.000000×) and O(N log N)
(28.673533×). **We report that bracket rather than a fitted exponent**: four points over a
20× range cannot separate O(N) from O(N log N). The brute-force reference is practical only up
to $N=3{,}000$ in the same harness (0.016587 s at $N=1{,}000$ and 0.178275 s at $N=3{,}000$;
beyond that the O(N²) sum is abandoned), which is precisely why **no crossover point** between
the tree and the direct sum is quoted.

### Peak memory

Peak CUDA allocation for a **single forward pass**, hidden 64
(`scripts/benchmark_memory.py`):

| N | HMMP (uncapped list) | HMMP (cap 2.5M) |
|---|---|---|
| 10,000 | 159.85 MB | 159.85 MB |
| 50,000 | 665.64 MB | 635.85 MB |
| 100,000 | 791.57 MB | 671.37 MB |
| 200,000 | 1058.81 MB | 730.23 MB |
| 500,000 | 2251.80 MB | 997.96 MB |
| 1,000,000 | 4820.69 MB | 1652.02 MB |
| **2,300,000** | **11794.97 MB** | **3780.78 MB** |

> **The capped and uncapped series are *different configurations* and must not be read as one
> function of $N$.** The cap is what the single-device 2.3M forward passes used.
>
> Both series stay far inside one 80 GB device at 2.3M, which is the entire content of the
> 2.3M claim: the operator's **interaction-list memory** is the binding constraint that an
> O(N²) method cannot meet, and it is met here. That is a **feasibility** statement, **not an
> accuracy** statement — the exact-force agreement above is measured at $N=2{,}000$. Also,
> these are `no_grad` **forward-pass** numbers and must not be read as a training budget.

### What these tables are not

The time table, the memory tables and the opening-angle error curve measure three different
quantities and must not be combined into a single curve. **None of them is a full-simulation
wall-clock**, and no such number is reported: the operator's cost inside a production loop
depends on how often the particle set changes, and therefore how often the cached tree and
interaction list must be rebuilt, which has not been benchmarked. The caching result is a
statement about repeated calls on a **static** particle set — which also means the operator is
not adaptive: any change to the positions invalidates the tree.

---

## Opening-angle and scaling sweep (real measurements, CPU)

The two panels of the sweep figure are regenerated locally rather than embedded here. Run
`python scripts/scaling.py && python scripts/make_figures.py`; the second script writes
`outputs/figures/fig1_left.pdf` and `fig1_right.pdf` alongside the other result artifacts.
An earlier version of this section embedded `figures/fig1_summary.png`, a filename no script in
this repository produces; the reference was removed rather than left pointing at nothing.

- *(left)* the measured relative force error **falls monotonically** as the opening angle is
  tightened — **0.0312507, 0.0116907, 0.0055946, 0.0032196, 0.0020573, 0.0014014** — with a
  geometric comparison curve drawn alongside. **Note what this does and does not show:** the
  multipole truncation is held fixed at **monopole only** (`use_quadrupole=False`) throughout,
  so this measures the **opening-angle** dependence, not the multipole-order dependence, and
  the comparison curve is a **scaling proxy**, not Proposition 3.1 evaluated with realised
  constants. Earlier versions of this README (and of the paper) described the swept axis as
  "multipole order `p`", which was wrong. The genuine multipole-order dependence is measured
  separately by `scripts/sweep_multipole_order.py` (see Verification 2 above).
  The artifact stores this $\theta$-sweep under the key `error_vs_order` although $\theta$ is
  the swept variable; the misnomer is flagged in `docs/PROVENANCE.md`.
- *(right)* HMMP forward time scales **near-linearly**, bracketed by O(N) and O(N log N),
  while the exact O(N²) force becomes intractable beyond a few thousand nodes.

---

## Installation

```bash
# CPU (fast tests / smoke)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# GPU (CUDA 12.1) with CAMELS real-data support
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[all]"
```

Core deps include `h5py` + `hdf5plugin` (to read the BLOSC-compressed CAMELS/
IllustrisTNG GADGET snapshots), `scipy` (KDTree graph build + smoothing), and
`torch` (CUDA build required for the GPU path).

---

## Quick start (small-scale smoke, CPU)

```bash
# 1. Generate a small synthetic cosmic density field + graph
python scripts/generate_data.py --n 5000 --out outputs/synthetic/n5000

# 2. Train on the synthetic field (a few epochs, pipeline smoke test only)
python scripts/train.py --config configs/train_small.yaml

# 3. Reproduce the paper figure from real measured numbers
python scripts/make_figures.py --results outputs/results

# 4. Reproduce the two headline operator measurements
python scripts/exact_nbody.py --opening-mode com   # rel 0.001996, cos 0.999998 at N=2,000
python scripts/sweep_multipole_order.py --opening-mode com   # ratio * theta = 2.374879 +- 0.117030
```

---

## Real-cosmology operator workflow

```bash
# Exact N-body agreement on a CAMELS subsample (N=2,000, theta=0.5, eps=1e-4).
python scripts/exact_nbody.py --snapshot data_cache/snapshot_014.hdf5 \
  --max-particles 2000 --theta 0.5 --softening 1e-4

# Multipole-order (p) x opening-angle (theta) grid against the exact sum.
python scripts/sweep_multipole_order.py --snapshot data_cache/snapshot_014.hdf5 \
  --n-list 2000 8000 32000 --theta-list 0.15 0.20 0.25 0.30 0.40 0.50 0.60

# Forward-time scaling and the opening-angle error sweep.
python scripts/scaling.py

# Peak-memory scaling to 2.3M, capped and uncapped.
python scripts/benchmark_memory.py --n-list 10000 50000 100000 200000 500000 1000000 2300000
```

See [`scripts/exact_nbody.py`](scripts/exact_nbody.py),
[`scripts/sweep_multipole_order.py`](scripts/sweep_multipole_order.py),
[`scripts/scaling.py`](scripts/scaling.py) and
[`scripts/benchmark_memory.py`](scripts/benchmark_memory.py) for full CLI options.

---

## Repository layout

```
laniakea_hmmp/
├── data/        # synthetic generator + public data adapters + graph construction
├── models/      # barnes_hut (octree+multipole), gravity (message fn), hmmp (operator), baselines, losses
├── evaluate/    # power spectrum, topological distance, permutation significance
├── train/       # trainer, evaluator, CLI
├── viz/         # paper-figure plotting
scripts/         # entry-points: exact_nbody, sweep_multipole_order, scaling, benchmark_memory,
                 #               generate_data, make_figures, make_dataset_figures
configs/         # yaml configs for small / mid / full-scale runs
tests/           # unit + smoke tests (CPU-friendly)
docs/            # DERIVATION.md (proof notes), PROVENANCE.md (number -> artifact map), REPRODUCTION.md
```

---

## Reproducing the paper

See [`docs/PROVENANCE.md`](docs/PROVENANCE.md) for the authoritative map from every number in
the paper to the artifact that produced it — including the artifacts behind the withdrawn
density-reconstruction experiments.

> **On `docs/REPRODUCTION.md`.** A guide by that name exists in the development tree but is **not
> part of this release**. It predates the withdrawal described at the top of this file, still
> documents the reconstruction / baseline / cross-simulator experiments, and carries numbers that are
> no longer the paper's — its exact N-body row in particular is pre-D8 and disagrees with the
> published value. It is named here only so that a reader who encounters a reference to it knows why
> it is absent. Where it and `docs/PROVENANCE.md` disagree, `docs/PROVENANCE.md` is authoritative,
> and the hardware and data-preparation steps it covered are in the Installation section above.

For the theory, see [`docs/DERIVATION.md`](docs/DERIVATION.md): the closure argument for the
operator-space error bound, its explicit assumptions (Lipschitz update + contractive
aggregation + truncated multipole remainder), the derivation of the multipole remainder A3 and
its index shift, how it differs from the classical Barnes–Hut force bound, and the scope of the
novelty claim.

**Pinned code version.** Every number reported in the paper was produced from the state
tagged **`v1.2-paper`** — the same tag `paper.tex` cites:

```bash
git checkout v1.2-paper     # exact code that produced the reported numbers
pytest tests/ -q            # 81 pass, 1 skip: the full CPU suite at this tag
```

Use that tag (not `main`) if you are trying to reproduce a specific number, since later
commits may add analyses on top. The older `v1.0-paper` and `v1.1-paper` tags predate defects
D6 and D8 and must not be used for any number in this paper.

`tests/test_camels_adapter.py` needs `h5py` and `hdf5plugin` from the optional `[all]` extra; it
skips itself when they are absent rather than failing collection, so `[dev]` alone runs the rest.

---

## Citation

```bibtex
@misc{laniakea_hmmp,
  title  = {Differentiable Barnes--Hut Gravity: A Provable Second-Derivative Error Bound, and Its Validation at 16.7 Million Particles},
  author = {Laniakea-HMMP contributors},
  year   = {2027},
}
```

---

## References

Only verifiable, directly relevant references are listed. They are aligned with `paper.tex`'s
bibliography one-to-one: the same 16 entries, in the same order. Anything that supported the
withdrawn reconstruction application, or the ICML-era machine-learning framing, has been removed —
along with the machine-learning bibliography in the paper itself.

- Barnes, J. & Hut, P. (1986). A hierarchical O(N log N) force-calculation algorithm.
  *Nature*, 324, 446–449.
- Cheng, H., Greengard, L. & Rokhlin, V. (1999). A fast adaptive multipole algorithm in three
  dimensions. *Journal of Computational Physics*, 155(2), 468–498. **Read.** The classical FMM
  error analysis, and the most plausible place a pre-existing derivative bound could hide. It
  states the classical *potential* remainder — Theorems 2.1–2.4 give the remainders of the
  multipole expansion, the local expansion and the two translation operators, all for Φ, and
  Theorems 2.6–2.7 are exact rotation identities — and its numerical error column is an L₂ error in
  Φ. **No derivative remainder appears in it.** `PROVENANCE.md` §4d item 6; `paper.tex` D7.
- Dehnen, W. (2002). A hierarchical O(N) force calculation algorithm. *Journal of Computational
  Physics*, 179, 27–42 (arXiv:astro-ph/0202512).
- Dehnen, W. (2014). A fast multipole method for stellar dynamics. *Computational Astrophysics and
  Cosmology*, 1, 1 (arXiv:1405.2255).
- Fognini, E. M., Betcke, M. M. & Cox, B. T. (2025). Learning Green's operators through hierarchical
  neural networks inspired by the fast multipole method. *arXiv:2509.20591*.
- Grama, A., Sarin, V. & Sameh, A. (2000). Improving error bounds for multipole-based treecodes.
  *SIAM Journal on Scientific Computing*, 21(5), 1790–1803.
- Greengard, L. & Rokhlin, V. (1987). A fast algorithm for particle simulations.
  *Journal of Computational Physics*, 73, 325–348.
- Grudić, M. Y. & Hopkins, P. F. (2020). A general-purpose timestep criterion for simulations with
  gravity. *MNRAS* (arXiv:1910.06349). The practical motivation: GIZMO advances particles on a
  tidal-tensor timestep while its accuracy parameter is calibrated on the force.
- Kraft, R., Bruckner, F., Suess, D. & Abert, C. (2026). jaxFMM: An adaptive, GPU-parallel
  implementation of the fast multipole method in JAX. *Journal of Computational Physics*, 564,
  115130 (arXiv:2511.15269).
- Kvasiuk, O. et al. (2024). Reconstruction of continuous cosmological fields from discrete tracers
  with graph neural networks. *arXiv:2411.02496*.
- Li, Z. et al. (2020). Multipole graph neural operator for parametric partial differential
  equations. *NeurIPS*.
- Salmon, J. K. & Warren, M. S. (1994). Skeletons from the treecode closet. *Journal of
  Computational Physics*, 111, 136–155.
- Springel, V. (2005). The cosmological simulation code GADGET-2. *MNRAS*, 364, 1105–1134.
- Stücker, J. & Foldal, O. (2026). JZ-FMM: GPU-native differentiable N-body simulations with the
  fast multipole method. *arXiv:2609.09307*.
- Villaescusa-Navarro, F. et al. (2023). The CAMELS project: public data release.
  *ApJS*, 265, 54 (arXiv:2201.01300).
- Zel'dovich, Y. B. (1970). Gravitational instability: an approximate theory for large-density
  perturbations. *A&A*, 5, 84.

---

## License

Apache-2.0. See [`LICENSE`](LICENSE).
