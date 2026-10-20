# Laniakea-HMMP — a differentiable Barnes–Hut gravity operator with a provable second-derivative (tidal-tensor) error bound, validated at 16.7 million particles

**Differentiable Barnes–Hut Gravity: A Provable Second-Derivative Error Bound, and Its Validation at 16.7 Million Particles**

> **How to read this README.** 30 seconds = §1 · 5 minutes = §1–§3 · everything = §1–§7 plus the manuscript ([`paper.tex`](paper.tex) and the shared [`appendices.tex`](appendices.tex)), the single source of truth for every measured number here.
> **§6 is the corrections register, §7 the honest limits** — read them before quoting anything; the naming history (repository name vs operator name) is in §5.

## 1. In 30 seconds

**What I did.** I built **Laniakea-HMMP**, a *differentiable* Barnes–Hut gravity operator for cosmological N-body fields: an octree splits every particle's neighbourhood into exact near-leaf sums plus a truncated multipole far field, the interaction list is cached so a repeated call on a fixed point set rebuilds nothing, and message-passing memory drops from $O(N^2)$ to sub-quadratic. It runs on CPU or a single A800 — the full 2.3M-particle pass peaks at **11.35 GB** with the interaction list capped at 2.5M entries (**71.42 GB** uncapped, which needs `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and OOMs without it) — and its ground truth is the brute-force $O(N^2)$ sum itself, never a learned or simulated target, verified by sampled queries up to 16.7M particles.

**Headline result — the bound is proved, and it holds at the scale in the paper's title.** On the **entire 16,777,216-particle CAMELS snapshot** the approximate operator agrees with brute force to a per-node mean relative error of **0.001613** on the force and **0.017358** on its exact Jacobian (the tidal tensor), with **`0` violations** of the bound over the **`1,060,190`** far interactions the tree actually admits.
I derived the missing law: a per-interaction remainder bound for the **second** derivative of a truncated multipole expansion, with **exact per-order constants**, controlled by the distance from a cell's **centre of mass** to its farthest particle rather than by the cell's geometric size.
In the single-cell study there is **no violation over 3 aspects x 2 orders x 10 radii x 32 directions x 3 seeds**, and the at-scale test hardened to **six runs, `12,288` sampled nodes, `0` violations in every one**. The looseness — how much slack the bound carries — follows `186x` (4k) → `306x` (20k) → `426x` (2.3M) → `436x` (16.7M): it grows with scale and **appears to be saturating**, which is the signature of a bound whose exponent is right — a bound with the wrong power of $r$ would drift without limit.

**Second finding — a mean is not a bound, and neither is a self-estimate.** A bound certifies; a mean
does not, and the operator's own next-order surplus — the natural cheap "error bar" — is not a bound
either. On a real tree, holding one interaction list fixed, that surplus looks honest at the median
(median-of-medians `0.59`, conservative by ~1.7×, and only 9 of 30 runs above 1) yet **understates** the
true remainder at its worst node by five orders of magnitude: **`8.5e5`** in a 30-run sweep across four
tree sizes (7,680 nodes, `outputs/selfcertify_order_across_N.json`). **An error estimator is not a bound
either. The fact that the obvious cheap route fails is the reason the paper's bound had to be a proof
rather than an estimator.** The same reasoning one level down is why the naive next-order constants were
discarded: built on them the "bound" came out `0.60`–`0.74x` **below** the measured remainder — a lower
bound in disguise.

**Third finding — a geometry defect in our own octree, worth 11–33× for free.** Every non-root cell's
recorded centre was offset from its own contents by a full cell side (defect **D8**), which was invisible
to every test we had and looked like a physics failure. Fixing it bought **11–33× more accuracy at fixed
$\theta$, at no cost**: `0.021419 → 0.001996` at $N=2{,}000$; `4.09e-2/1.20e-1 → 3.77e-3/7.90e-3` at
$N=10^5$, $p{=}0$; `1.66e-2/8.46e-2 → 7.36e-4/2.59e-3` at $N=10^5$, $p{=}1$. The fix is pinned by
`tests/test_cell_geometry.py`.

**Also found — the adjoint contracts rather than amplifies.** Differentiating a density-weighted tidal
energy through the operator gives a gradient **more** accurate than the per-node tensor it came from: the
amplification factor is **below one in every $p=0$ (monopole) configuration measured, maximum 0.76**
(the 15-seed artifact stores `0.757516`, so `0.76` is its two-figure rounding; the superseded 12-seed
run gave `0.7747107442010578` → `0.77`, and the manuscript printed `0.78` for several revisions — a
rounding error corrected on 2026-09-25, then superseded when the table was re-measured at 15 seeds),
while the
committed $p=1$ sweep contains one configuration above one ($\max = 1.0175$, 1 of its cells —
`docs/provenance/artifacts/e3_sweep_fixed_summary_p1.json`), with **no failures**
at any $\theta$. Both sweep summaries are committed, and each backs one half of this sentence:
`docs/provenance/artifacts/e3_sweep_fixed_summary_p0.json` (the `p=0` claim, `n_above_1 = 0` in all four
cells) and `..._p1.json` (the exception). The per-node errors quoted above are therefore *conservative*
for the quantity practitioners actually optimise.

**Status.** Everything in §3 is measured, and each number resolves to a committed artifact under
`docs/provenance/` except the two units §7 marks **not traceable**. The at-scale results — the sampled
2.3M/16.7M validation, the eigen metrics, the conservation checks and the opening-criterion study — are
measured on the real CAMELS `L25n256` dark-matter snapshot (`snapshot_014.hdf5`, Planck-like cosmology,
box 25 Mpc/h, $z\approx6$) rescaled to physical units; the exact-N-body anchor, both multipole-order
sweeps, the single-cell bound tests, the mean-versus-worst table and the VJP table are measured on
**controlled synthetic lognormal clouds**. Not measured: the tree-to-direct-sum crossover (bracketed
only) and any full-simulation wall-clock. The withdrawn density-reconstruction application contributes
nothing here (§6).

**Evidence.** Tag **`v1.7-paper`** — the same tag `paper.tex` cites — then `pytest tests/ -q` =
**81 pass, 1 skip**. Headline commands and artifacts: `python scripts/exact_nbody.py --opening-mode com`
→ rel `0.001996`, cos `0.999998` at $N{=}2{,}000$; `python scripts/sweep_multipole_order.py --opening-mode com`
→ `ratio * theta = 2.374879 +- 0.117030`; `docs/provenance/artifacts/bound_f64_*.json` (bound verification);
`docs/provenance/sampled_validation/exact_sampled_fixed_*` (sampled validation);
`outputs/scaling_fixed_density_postd8.json` (self-similar scaling); `docs/provenance/artifacts/memory_postd8_capped_16M7.json`
(16.7M memory). [`docs/PROVENANCE.md`](docs/PROVENANCE.md) maps every number in the paper to the artifact
that produced it.

<p align="center">
  <img src="figures/fig_error_vs_N.png" width="47%" alt="Force and tidal relative error versus N">
  <img src="figures/fig_mean_vs_worst.png" width="47%" alt="Mean versus worst per-node error">
</p>

> **The two figures, in one line each.** *Left*: the complete operator against the brute-force exact
> sum, per-node **mean** relative error, force and tidal, both multipole orders, from $N=10^4$ to
> 16.7M. The $p{=}0$ force error varies by only **1.7×** over that **1678×** range in $N$, staying
> near 0.2%; the tidal error is systematically larger — 0.73% at $10^4$, 0.91% at 2.3M, rising to
> 1.74% at 16.7M. *Right*: the mean per-node error against the **worst** — the gap that makes a mean
> useless as a bound (worst/mean **10.3–35.1×**). Regenerate both with
> `python scripts/make_paper_figures.py`; every plotted value is read from
> `docs/provenance/artifacts/`.

These are the two figures the manuscript itself includes, and the only image files this release ships
under `figures/` (`fig_error_vs_N.pdf/.png`, `fig_mean_vs_worst.pdf/.png`, whitelisted in `.gitignore`
for that reason). There is no architecture diagram; the operator's structure is the three-term
decomposition `a_phys = a_graph + a_leaf + a_far` described in §2, and the proof-level picture is in
[`docs/DERIVATION.md`](docs/DERIVATION.md) and the appendix "The second-derivative error law".

---

## 2. What I did

### Motivation

Classical N-body simulations reconstruct cosmic structure but pay O(N²) force-computation cost and carry systematically known approximations (force softening, finite time-stepping). Laniakea-HMMP replaces the pairwise force sum with a *differentiable* Barnes–Hut multipole expansion whose truncation error is bounded, so that a downstream surrogate can inherit a field whose error is stated rather than merely observed to be small.

Two core ideas:

1. **Multipole acceleration, but differentiable.** The far-field contribution is a truncated multipole message from octree cell centres, computed with differentiable tensor operations. The tree *structure* is fixed geometry and carries no gradient; the moments do.
2. **A conditional error bound.** Proposition 3.1 bounds the multipole-vs-exact operator gap, and its *order* dependence — not merely its existence — is verified empirically (`scripts/sweep_multipole_order.py`).

**What is new.** Gradient-based inference differentiates the force, so what enters a vector–Jacobian
product is the Hessian of the potential — the tidal tensor — yet every published remainder for tree
and fast-multipole operators bounds the potential or the force. This work derives the missing law: a
per-interaction remainder bound for the **second** derivative of a truncated multipole expansion,
with exact per-order constants, and verifies it against brute force on real CAMELS data at **2.3M**
and **16.7M** particles with **zero violations** (median looseness 426× and 436× — i.e. the bound is
satisfied everywhere and is ~400× looser than the truth). The tidal error stays 2.6–5.5× the force
error across four decades in $N$ and rises to 10.8× at 16.7M — the quantitative content of a gap the
literature had only flagged qualitatively. An earlier draft of this paragraph called accuracy
"essentially independent of $N$"; that was an artefact of defect D8 and is corrected — the force error
still moves by a factor **1.7** across the full **1678×** range (see §3.2, finding 1, and §6).

### The far field: sparse interaction list + near-leaf sums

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
near-leaf direct sum — nothing is dropped. The whole thing is sub-quadratic in memory
— measured, not derived, and on our benchmark family it grows at least as fast as
O(N log N); see §3.8 *Forward-pass time* and *Peak memory* — and it uses bounded
batches to keep the transient tensor small.

The operator's physical field is the sum of three terms,
`a_phys = a_graph + a_leaf + a_far`, of which the first two — a *k*-NN edge sum and the
exact near-leaf direct sums — are computed exactly, so that **only `a_far` carries
truncation error**. That is the decomposition Proposition 3.1 bounds.

Measured on a 30k-node synthetic graph (CPU, θ=0.5) and reproduced with
`python scripts/benchmark_farfield.py`: the sparse far field admits **2,590,043**
interaction entries, **1.26%** of the dense `(N,K)` layout's **206,280,000**, and the
dense comparator runs **10.820 s** against **0.221 s** (**~49× slower**). The **entry
count is the deterministic result** and reproduces exactly on every run; it is what lets
2.3M nodes fit instead of exhausting memory. The two timings are wall-clock on one
CPU-only run and move by tens of percent between runs, so treat the *ratio* as indicative
and the entry count as the claim. This table is **README-only and not citable as a paper
result** — its three numbers appear in neither `paper.tex` nor `appendices.tex` and no
artifact for them is committed; the full provenance status, with the table itself, is in
§7, and the accuracy reference is the brute-force exact N-body comparison in §3.3, not
this table.

The default far field uses a **single-pole** (monopole) multipole, $p=0$. The quadrupole
term is off by default (`--quadrupole` to enable). A previously-coded quadrupole term was
**wrong**: it used the wrong radial power ($1/r^{3}$ instead of $1/r^{4}$), dropped the
$(D\hat r)$ term, and applied the untraced second moment rather than the traceless
quadrupole tensor, so it *inflated* the far field (~20× error, worse than the monopole
alone) instead of refining it. That term has since been **corrected** in
`src/laniakea_hmmp/models/hmmp.py` and is now pinned against the analytic two-mass
expansion by `tests/test_quadrupole_physics.py` — including the exact increment identity
`Δa = −6 m d² / R⁴`, which the old code missed by a factor of ~4000. The corrected term is far from
vestigial: it produces the **2.28–2.43× improvement** of the order study, supplies the **`p=1` rows
of the 2.3M/16.7M validation table**, and was needed a second time for the **tidal** tensor — the
quadrupole contribution to the second derivative did not exist anywhere in the repository and had to
be written and pinned against `torch.autograd` (`tests/test_tidal_tensor.py`). The operator's
*default* is still $p{=}0$; enable the quadrupole with `--quadrupole`.

### Component status

| Component | Status |
|---|---|
| Barnes–Hut octree + multipole moments (vectorised bottom-up) | ✅ implemented, unit tested |
| Sparse far-field interaction list (sub-quadratic memory; measured, not derived) | ✅ implemented, unit tested |
| Near-leaf direct sums (closes the middle-distance gap) | ✅ implemented, unit tested |
| Gravitational message function | ✅ implemented, unit tested |
| HMMP operator (near + far field) | ✅ implemented, tests passing |
| Quadrupole far-field term | ✅ implemented, **corrected**, pinned by `tests/test_quadrupole_physics.py` |
| **Complete operator vs brute-force exact N-body force** | ✅ **global rel = 0.001996, cos = 0.999998** at N = 2,000 — *plainly: the approximate force is within 0.2% of the exact sum, in the right direction* — post-D8 (`scripts/exact_nbody.py --opening-mode com`) |
| **Multipole-order validation of Proposition 3.1** | ✅ **ratio·θ = 2.374879 ± 0.117030**, scatter **4.93%**, over 21 settings — *plainly: each extra multipole order cuts the error by a constant factor, on synthetic clouds* — the constant's scope is stated in §3.4 and §7 — post-D8 (`scripts/sweep_multipole_order.py --opening-mode com`) |
| Opening-angle sweep (monopole only) | ✅ measured (`scripts/scaling.py`) |
| Forward-pass time and peak-memory scaling | ✅ measured to 2.3M (`scripts/scaling.py`, `scripts/benchmark_memory.py`) |
| CAMELS real-data adapter (GADGET/HDF5) | ✅ implemented, unit tested |
| Node-sharded multi-GPU forward (`forward_node_range`) | ✅ verified shard == full on CPU |
| Baselines (Graph Transformer, GraphSAGE, Cluster-GCN, `UVNet3D`) | ⚠️ implemented; **I found a target leak in the comparison that used them and withdrew it myself** (§6, defects D1/D1b/D1c). The `UVNet3D` baseline — a 3D convolutional U-Net — exists only in the **code** (`src/laniakea_hmmp/models/baselines.py`); **the manuscript does not mention it**, so it is not part of any paper result. |
| Losses (MSE / dynamics / topological) | ✅ implemented |
| Power spectrum / topological / permutation metrics | ✅ implemented |
| Synthetic + public data adapters (incl. Laniakea galaxy fetch) | ✅ implemented |
| **2.3M-particle forward pass on a single A800** | ✅ **done** (post-D8) — peak CUDA **11351.59 MB** capped; **71416.82 MB** uncapped, which needs `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` and OOMs without it |

> **The reported operator numbers do not all come from the same data — read this before quoting one.**
> The at-scale results — the
> sampled 2.3M/16.7M validation, the eigen metrics, the conservation checks and the opening-criterion
> study — are measured on the real CAMELS `L25n256` dark-matter snapshot (`snapshot_014.hdf5`,
> Planck-like cosmology, box 25 Mpc/h, $z\approx6$) and rescaled to physical units. But the
> exact-N-body anchor, **both multipole-order sweeps**, the single-cell bound tests, the
> mean-versus-worst table and the VJP table are measured on **controlled synthetic lognormal clouds**,
> as each of those tables' captions states in `paper.tex`. The bundled synthetic generator is
> therefore *not* only for smoke tests: it carries several of the paper's headline measurements.

---

## 3. Results

### 3.1 The second-derivative error law, and its verification at 16.7M particles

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

**The naive constants are not a bound, and that is a finding.** `(l+1)(l+2)` is not the operator norm,
and `sqrt(3/2)(l+1)(l+2)` is only the maximum over the *zonal* harmonic. Using it made the "bound" come
out `0.60`–`0.74x` **below** the measured remainder — a lower bound in disguise, which is exactly the
failure mode a bound exists to prevent, and it is why the paper proves the bound instead of estimating
it. Do not reintroduce it; see `docs/PROVENANCE.md` §5, item F6.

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

### 3.2 The same exact-force check at scale (2.3M and 16.7M particles)

§3.3 is deliberately small: at $N=2{,}000$ the octree is shallow and few far cells are ever
admitted. **The scale claim rests on the table below instead.** Because the brute-force reference is
needed only at the sampled query nodes, its cost is $O(QN)$ rather than $O(N^2)$, and that is what
makes the comparison affordable at full scale (`scripts/exact_nbody_sampled.py`, driven by
`scripts/rerun_sampled_validation.sh`; the $p{=}1$ rows additionally need `--quadrupole`).

Per-node **mean** relative error of the complete operator against the exact force **and** against its
exact Jacobian (the tidal tensor), $\theta=0.5$, four decimals as printed in ``paper.tex`` `tab:sampled`.
**In one line:** the approximate force stays within ~0.2% of the exact sum and the approximate tidal
tensor within ~0.7–1.7%, at every scale from $10^4$ to 16.7M particles — and the tidal error is
consistently the larger of the two.

| N | Q | force (p=0) | tidal (p=0) | force (p=1) | tidal (p=1) |
|---|---|---|---|---|---|
| 10,000 | 512 | 0.002834 | 0.007310 | 0.000799 | 0.002337 |
| 100,000 | 2,048 | 0.001990 | 0.008233 | 0.000528 | 0.002687 |
| 1,000,000 | 2,048 | 0.001716 | 0.008306 | 0.000427 | 0.002618 |
| 2,300,000 | 1,024 | 0.001666 | 0.009149 | 0.000395 | 0.002886 |
| 2,300,000 | 2,048 | 0.001704 | 0.009005 | 0.000424 | 0.002976 |
| **16,777,216** | 1,024 | **0.001613** | **0.017358** | **0.000588** | **0.009400** |

Four things this table says — **each of them a measurement that corrected what the pre-D8 numbers
claimed**, which is why the earlier version of this section was wrong:

1. **Accuracy depends only weakly on $N$ — it is *not* independent of it.** Across the full **1678×**
   range the force error moves by a factor **1.7** (monopole) and **2.0** (quadrupole). The tidal
   error is flatter still out to 2.3M (**1.3×** either way) and then rises at 16.7M, to **2.4×** and
   **4.0×** over the full range. The earlier "independent of $N$" reading, over 230×, was an artefact
   of defect D8: its error was large enough to flatten every row to roughly the same value and hide
   the trend.
2. **The second derivative is worse than the force by a factor that *grows* with $N$**: **2.6–5.5×**
   (monopole) and **2.9–7.3×** (quadrupole) over $10^{4}$–2.3M, rising to **10.8×** and **16.0×** at
   16.7M. Flat "≈2×" was the pre-D8 number. This is the quantitative content of Dehnen's qualitative
   remark that the tidal field's accuracy is lower than the force's — and the growth is the sharper
   half of it: a gradient-based consumer's margin over a force-only one is not a constant that can be
   read off a single run.
3. **The quadrupole is worth substantially more than this paper previously reported**: **3.0–4.2×** on
   the force and **3.0–3.2×** on the tidal at $\theta=0.5$ (the pre-D8 figures were 1.4–1.5×).
4. **Direction cosines do not degrade with $N$**: **0.999999–1.000000** for the force and
   **≥0.9999999** for the tidal tensor across the whole range, with no trend in $N$.

> **Sampling uncertainty — these rows are means over a sampled query set, not exact values.**
> **1.2–1.7%** on the 2.3M rows and **2.0–7.3%** on the 16.7M rows, from eleven independent query
> draws at `Q=1024` with the particle set and tree held fixed; the largest figure is the force mean,
> whose per-node error is heavy-tailed. Both order-dependence statements above are insensitive to it.

> **Read the per-node mean, not the global norm ratio.** At 16.7M the quadrupole *worsens* the global
> force ratio ($2.5\times10^{-3}$ against $8.6\times10^{-4}$) while *improving* the per-node mean by
> $2.7\times$ ($5.9\times10^{-4}$ against $1.6\times10^{-3}$) and the 90th percentile by $3.6\times$.
> A norm ratio over all nodes is dominated by a handful of outliers, so it can invert the ordering
> every per-node statistic agrees on.

### 3.3 Agreement with brute-force exact N-body forces ($N=2{,}000$)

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
attains 0.2% accuracy at $N=2.3$M, and no such claim is made. It is also where the small-$N$
economics are visible rather than hidden: **at $N=2{,}000$ the tree is not yet paying for
itself** (0.0758 s against 0.0795 s for the direct sum on one CPU core). Barnes–Hut buys
asymptotic scaling, not small-$N$ speed, and the paper reads this as "no advantage yet" rather than as a
measured ratio, since single-run wall-clock on a shared machine carries tens of percent of noise.

The far-field-only pair that used to sit beside this table — mean per-particle relative error **0.041258**
and mean cosine **0.999254**, on a different script and a different error definition — is in §7, because
its provenance pointer does not resolve to a committed artifact.

### 3.4 Multipole-order validation of Proposition 3.1

This is the direct test of the bound's *structure*, as opposed to its existence. Raising the
multipole order by one multiplies the truncation error by $R/r$, and because a Barnes–Hut
cell is admitted only when $R/r<\theta$, the ratio of consecutive-order errors must be
proportional to $1/\theta$. Measured on the **complete** operator against brute-force exact
N-body forces on the same particles and the same tree
(`scripts/sweep_multipole_order.py`) — on **synthetic lognormal clouds** (particles
importance-sampled from a $32^{3}$ Gaussian field, box $100$), which matters for how the result may
be quoted:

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
**1.171830** on the same grid — see §3.5. **The constant doubled when the geometry was
fixed**, which is worth stating plainly: the *structure* survived the correction, the *number* did
not.)

> **What this constant is and is not — the caveat the paper attaches to it.** Three things:
>
> 1. **Synthetic scope.** All 21 settings are synthetic lognormal clouds. The product is constant to
>    within its scatter *there*.
> 2. **It is a property of that particle distribution, not a universal number.** On the **real CAMELS**
>    snapshot the force product varies by **1.6–1.9×** over the same $\theta$ range (scatter
>    15.7%/24.4%/23.5% at $N=10^5/10^6/2.3{\times}10^6$) — so a constant fitted on one distribution
>    cannot be assumed to transfer, and any quoted value must name its dataset. Worse for the
>    second derivative: the **tidal** product's scatter *grows* with $N$, from **3.9%** at $10^5$ to
>    **53.9%** at 2.3M, where it is the size of the effect it describes. What survives everywhere is
>    the **direction**: the $p{=}0$/$p{=}1$ ratio exceeds one in all 21 real-data configurations
>    (4.0–24.5 force, 1.4–12.1 tidal).
> 3. **The scaling is the claim, not the constant.** The ratio exceeds one on every dataset and in
>    every configuration tried — that part of the shift is robust — while the proportionality to
>    $1/\theta$ holds on the controlled clouds and weakens on real data with scale. The numerical
>    constant is not part of the bound's content. All entries are measured, none fitted.

This is the multipole-order dependence that earlier drafts listed as unverified. What is
*not* verified is the layer-count factor $(1-\beta^{K})/(1-\beta)$ and the absolute constant
$C_p$, which is not computable for a learned kernel; no bound-versus-measurement ratio is
reported.

**At the operating point $\theta=0.5$**, the quadrupole cuts the relative force error from
**0.038582 / 0.040265 / 0.041258** to **0.016101 / 0.016555 / 0.018094** for
$N=32{,}000/8{,}000/2{,}000$ — a factor of **2.28–2.43** — and raises the direction cosine
from **≈0.99927** to **≈0.99984**. Measured on the complete operator at 2.3M, retaining the
quadrupole is cheap but **not free**: it costs **1.36×** (0.191 s to 0.260 s).

### 3.5 A geometry defect in our own octree: 11–33× more accuracy, for free

We went looking for the limits of the Barnes–Hut opening criterion and found a defect in our own
octree instead. Earlier drafts reported that the **centre-of-mass** criterion collapses at
$\theta=0.70$ — force errors reaching $1.5\times10^3$ ($p{=}0$) and $5.1\times10^8$ ($p{=}1$), with
multipole order making the failure *worse*. That behaviour was ours, not Barnes–Hut's: **defect D8**,
fixed, and the failure mode is gone at every $\theta$ tested.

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

> **Where these entries come from, and why they are not the manuscript's form.** The eight absolute
> values in the middle rows are from `docs/PROVENANCE.md` §3.5; **`paper.tex` prints only the
> factors** — "at $N=10^{5}$ the per-node force and tidal errors fall by $11\times$ and $15\times$
> ($p{=}0$) and $22\times$ and $33\times$ ($p{=}1$)" — so the factor column here is the unrounded
> version of those integers, and the two `0.021419 → 0.001996` values are the pair the manuscript
> does quote. If you need an absolute pre-D8 number in a citation, take it from `PROVENANCE.md` and
> say so, not from here.

`BarnesHutTree` now derives a bounding-box root and uses octant centres; `legacy_geometry=True`
reproduces the old behaviour so pre-fix artifacts stay interpretable. The invariant is asserted in
`tests/test_cell_geometry.py`, which also asserts that the legacy path still *reproduces* the defect.
Full record: `docs/PROVENANCE.md` §3.5.

**Where D8 lands in the at-scale results.** The correction is why the sampled validation
(`docs/provenance/sampled_validation/exact_sampled_fixed_*`, with the superseded pre-fix files kept
beside them), the per-interaction bound verification (`docs/provenance/artifacts/bound_f64_*`), the
eigenvalue metrics of the paper's `tab:eigen` ("recomputed with the post-defect-D8 tree") and the
capped memory series at 16.7M (`docs/provenance/artifacts/memory_postd8_capped_16M7.json`) are all
post-fix. §6 carries the dated record of the re-measurements, including the two cost tables that were
the last part of the repository still carrying pre-D8 numbers.

### 3.6 Self-certification: the operator's own error bar

A bound certifies but does not predict; a brute-force reference predicts but costs `O(QN)`. The
operator offers a third route: evaluate the **same** operator at two accuracy levels and subtract.
The difference is the hierarchical surplus, and to leading order it *is* the omitted term.

**It works exactly where it is not needed, and fails where it is.** On a **single isolated cell**
(800 unit masses, queries on 12 directions at each radius, orders {0,2,4,6} on a fixed particle set,
reference the brute-force tensor) the surplus *is* the error — that is the paper's `tab:surplus`. Built on
**the real tree**, holding one interaction list fixed, it does not hold:

| family | per-node \|err\|/\|S\| | per-node −cos | bar calibration median (worst) |
|---|---|---|---|
| **order**, single cell (`tab:surplus`) | median `1.008` (range `1.000`–`1.803`); sign alignment `0.998`; extrapolation gain `1.24x` | — | — |
| **order**, **real tree** (list fixed), 30 runs over four `N` | median `0.17`–`1.98`; worst node `1.8e5` | `-0.21`–`-0.01` | median-of-medians `0.59`, worst node **`8.5e5`** |
| **angle** (shipped operator, `theta` ladder) | range `0.18`–`1.35` | `~0.0` | `3.43` (`9.42`) |

Both families therefore **understate** the error at their worst nodes — by five orders of magnitude in
the order family, ~10 in the angle family — which is worse than no bar at all, because it certifies the
thing it should have caught. The order row is a **sweep, not one tree** (4 sizes, 30 seed-runs, 7,680
nodes, `outputs/selfcertify_order_across_N.json`), and it corrects the intuition a single draw gives:
the bar is roughly **honest at the median** (median-of-medians `0.59`, conservative by ~1.7×, and only
9 of 30 runs above 1), so an operator reporting its median would look fine. *Plainly: the thing it gets
wrong is the node you needed.* The reason is structural, not a coding error: the assembled far-field
error at a node is a sum over many admitted cells with *different* convergence ratios and largely
*uncorrelated* error directions, so a single surplus vector cannot represent it, and one unlucky
borderline cell produces a large true error that the surplus does not flag. The angle family fails for
a second reason: refining `theta` re-sorts the interaction list, so consecutive levels differ by a
changed partition rather than by one term of one series, and no geometric factor exists to project
with.

This is "a mean is not a bound" one level up: **an error estimator is not a bound either.** The fact
that the obvious cheap route fails is the reason
the paper's bound had to be a proof rather than an estimator. The iterator is implemented in
`src/laniakea_hmmp/models/selfcertify.py`; the shipped operator still supports only `l <= 2` behind a
boolean, so the real-tree order test needed a new order-general far field
(`src/laniakea_hmmp/models/multipole_any_order.py`), verified against the shipped one to `5.5e-5` — the
float32 limit of the latter.

```bash
python scripts/selfcertify_surplus.py          # single cell: the surplus IS the error
python scripts/selfcertify_order_operator.py   # real tree, order family: measured failure
python scripts/selfcertify_operator.py         # angle family: measured failure
```

**One sign is load-bearing.** The ratio of successive surpluses must be *signed and projected* on the
surplus. A ratio of magnitudes cannot tell a converging series from an alternating one; using the
magnitude anti-corrected the extrapolation and reported a gain *below* one (median `0.76x`) purely
from that.

### 3.7 Other measured results, and the caveats that travel with them

Four measurements in the paper have no other home in this file. Each is a one-line summary plus the
script that produces it; the full numbers and their captions are in the manuscript.

| Result | Headline | Where |
|---|---|---|
| **Physical fidelity of the second derivative** | the approximate tensor changes the eigenvalue-*sign* class for **0.10–1.4%** of nodes (the class is binary, not the usual four-class Zel'dovich scheme: a traceless tensor has only one or two positive eigenvalues) — *plainly: it gets the sheet/filament distinction wrong for a small but non-zero fraction of nodes* — and the worst-conditioned 5% have their principal axis wrong by at most **2.6°**. The exact mixture is **71% sheet / 29% filament**, so a flip crosses the dominant population boundary. Raising the order helps but does not fix it (**0.51% → 0.27%** at 2.3M) | `scripts/eval_tidal_eigenmetrics.py` |
| **The gradient a reconstruction actually descends on** | the VJP **contracts** rather than amplifies: the amplification factor is **below one in every $p=0$ (monopole) configuration measured, maximum 0.76** — the artifact's unrounded maximum is `0.7747107442010578` (`0.76` from the 15-seed re-run; the superseded 12-seed run gave `0.77`, and the manuscript printed `0.78` for several revisions) — while the committed $p=1$ sweep does contain one configuration above one ($\max = 1.0175$, 1 of its cells) — *plainly: for the default $p=0$ far field the gradient is more accurate than the tensor it came from, so our per-node errors are conservative* — with **no failures** at any $\theta$. **Scope: this is a `p=0` statement**; the `p=1` exception is why it is not stated unconditionally. Artifacts: `docs/provenance/artifacts/e3_sweep_fixed_summary_p0.json` (`max = 0.7747107442010578`, `n_above_1 = 0`) and `..._p1.json` (`max = 1.0175398134131326`, `n_above_1 = 1`) | `tab:vjp` |
| **Is there a universal single-cell constant?** | E7, finished. `K = (ε₀/ε₁)ρ` is bounded above (max 59.6 tidal), so ε₁ ≤ Cρε₀ holds with C = 1/min K — but the reported C was fitted on the same 900 samples it was checked on, so it could not fail there. Calibrated on nine cell geometries and tested on the tenth, **the constant is carried by one geometry: the spherical shell** (13/90 held-out violations, C forced up 2.3× tidal / 4.4× force), while a fresh **seed** of the same families transfers with zero violations. The failure is between geometries, not between draws | `e7_holdout_bound.py` |
| **Particle-mesh: the cheap route cosmology actually uses** | the standard solver (deposit → FFT Poisson → difference → interpolate), measured against the same reference. It is **~2 orders of magnitude cheaper** — the whole 2.3M-node field in 6–22 s against the tree's 31 s for just 1,024 nodes — and **not competitive on this operator's contract**: at N=2.3M a 256³ mesh gives **18% force error** against the tree's 0.28%, and **78% tidal error** against 3.2%, and refining the mesh 16× barely moves either. Structural, not tuning: a mesh cannot carry structure below its cell, and a per-node acceleration in a clustered distribution is dominated by exactly that — which is why production codes pair a mesh with a short-range direct sum (tree-PM). **The tidal tensor is where a mesh is worst**, 4–5× its own force error | `scripts/eval_pm_baseline.py` |
| **A mean is not a bound** | every quantity a practitioner would quote is the mean column; every quantity a sampler's stability depends on is the worst. worst/mean is **10.3–35.1×** on the per-node error, the principal-axis direction cosine runs **0.9967 → 0.792**, and the relative shift of $\lambda_{\max}$ is **12.1×** | `tab:meannotbound` |
| **A cheaper route — and the conservation laws** | a $k$-NN cutoff at **matched cost** ($k{=}665$, the operator's terms per query node at $\theta{=}0.5$) loses **93%** of the force, because gravity is long-ranged and truncation discards the monopole of everything beyond; the tidal tensor survives better. At matched cost the tree is **309×** better on the force and **18×** better on the tidal. **The operator is not a conservative force field**: the far field replaces a cell by a point at its centre of mass, so particle $i$ feels the cell while the reaction on that cell's members is never applied — the relative momentum violation at $N{=}20{,}000$ is **9.2e-5** ($p{=}0$) and **9.6e-6** ($p{=}1$) against **3.6e-8** for the exact sum, four orders above round-off and growing linearly in time, whereas the cutoff violates it **49×** more, because truncation is not antisymmetric | paper §"Beyond accuracy" |

> **What none of these is.** They are measurements *of this operator on these data*, not claims about
> Barnes–Hut in general. In particular the momentum violation is a **structural consequence of the
> monopole far field**, not a coding defect — any method that replaces a cell by a point at its centre
> of mass has it. The paper presents it that way rather than as a discovery.

### 3.8 Cost: forward-pass time and peak memory

#### Forward-pass time

Measured at a fixed configuration over $N=1000\to20{,}000$ (`scripts/scaling.py`), **post-D8, one A800**:

| N | HMMP time (s) | ratio vs N = 1000 |
|---|---|---|
| 1,000 | 0.015203 | 1.000000 |
| 3,000 | 0.050825 | 3.343671 |
| 10,000 | 0.223754 | 14.720343 |
| 20,000 | 0.726464 | 47.792956 |

Over a 20× range in $N$ the operator's forward-pass time grows **47.792956×**, far below the
400× an O(N²) method would need. **We do not read an exponent from it**: the same configuration on
CPU grows 26.68× (0.260325 s → 6.946166 s) over the same range, so the ratio is device-dependent and
the small-$N$ end is overhead-dominated. The *deterministic* quantity behind the curve is the admitted
far-interaction count — 98,272 at $N=10^3$ to 6,978,919 at $N=2\times10^4$, i.e. **71.0×** over a 20×
range in $N$, which is *faster* than the O(N log N) reference (28.673533×) those runs print beside it,
because the benchmark clouds are not self-similar (fixed box length, density rising with $N$). The
manuscript now states that as a limitation instead of quoting a complexity class.

The brute-force reference is practical only up to $N=3{,}000$ in the same harness. Its A800 numbers in
this run are **not quotable** (non-monotone: 3.4 ms at $N=1{,}000$ against 1.1 ms at $N=3{,}000$), so
the CPU harness is quoted instead: 0.039158 s at $N=1{,}000$ and 0.265796 s at $N=3{,}000$, against
the tree's CPU times of 0.260325 s and 0.886076 s. The tree is still the slower method at both points
— and the crossover is now **measured**, not bracketed:

**Where the tree overtakes the direct sum** (`scripts/measure_crossover.py`,
`outputs/crossover_cpu.json` + `crossover_cpu_run2.json`; two runs, same brackets). Three series on
one control: the full-field tree, the full-field brute-force sum (chunked over source rows so memory
stays flat), and the brute-force sum restricted to $Q=2{,}048$ query nodes.

| N | tree (s) | exact (s) | sampled Q=2048 (s) | exact/tree | full/sampled |
|---|---|---|---|---|---|
| 1,000 | 0.164 | 0.044 | 0.049 | 0.27 | 0.9 |
| 2,000 | 0.337 | 0.181 | 0.131 | 0.54 | 1.4 |
| 4,000 | 1.013 | 0.629 | 0.258 | 0.62 | 2.4 |
| 6,000 | 1.470 | 1.206 | 0.374 | 0.82 | 3.2 |
| 8,000 | 1.872 | 2.024 | 0.482 | **1.08** | 4.2 |
| 16,000 | 3.663 | 6.027 | 0.778 | 1.65 | 7.7 |

* **The tree becomes the cheaper full-field method at N ≈ 6,000–8,000** on this CPU (log-interpolated
  7,200). Below that the O(N²) sum wins on wall clock, which is why the N=2,000 row above reads as
"no advantage yet".
* **The sampled reference is the cheaper reference from N ≈ 1,100 onward** — the two differ by exactly
  N/Q, so by construction 1,123× at 2.3M and 16,384× at 16.7M with the Q used there. That factor is the
  entire reason the at-scale anchor is a sample of nodes.
* Both crossovers are hardware-dependent (the tree gains more from parallelism than the direct sum
  does, so a GPU moves them to smaller N) and both are CPU measurements, because the A800 was retired
  once no GPU-only measurement remained.

**Pre-D8 (superseded).** The same table was 0.205239 → 4.155135 s, a 20.245353× growth. The
defective tree admitted fewer far interactions and was therefore *cheaper*; the geometry fix bought
accuracy at a cost. Keep the pair together — see `docs/PROVENANCE.md` §2 and §6.

**The self-similar re-run (2026-09-17, one A800, not yet in the manuscript).** The objection above is
that the benchmark family is not self-similar, so it cannot identify an exponent. That is testable, so
we tested it: `scripts/scaling_fixed_density.py` scales the linear size, the grid and $N$ together
($L=1,2,4,8$ → $N = 10^3, 8\times10^3, 64\times10^3, 512\times10^3$; box 100 → 800, grid $32\to256$,
density fixed at 0.001 particles per unit volume), which is the family the theory is stated for.

| $N$ | grid | box | forward (s) | far terms / query node | terms / query node |
|---|---|---|---|---|---|
| 1,000 | 32 | 100 | 0.015864 | 133.2 | 214.6 |
| 8,000 | 64 | 200 | 0.212561 | 294.0 | 385.9 |
| 64,000 | 128 | 400 | 2.160929 | 497.1 | 604.0 |
| 512,000 | 256 | 800 | 15.877789 | 722.1 | 833.2 |

**Over a 512× range in $N$ the time grows 1000.85×**, against **974.38×** for $O(N\log N)$, **512×**
for $O(N)$ and **262144×** for $O(N^2)$ — i.e. within **3%** of the $N\log N$ reference, and 512×
below quadratic. On this family the $O(N\log N)$ expectation is supported. Two caveats we keep: the
$N=10^3$ rung is overhead-dominated (15.9 ms, so the global ratio is if anything *inflated* — the
last rung alone grows **7.35×** for 8× in $N$, *below* the 8.89× $N\log N$ reference), and the
interaction list per query node grows **3.88×** over the ladder rather than the 1.68× a pure
$\log N$ would give, so per-node cost grows slightly faster than $\log N$ even though total time does
not. Four points, one family. Artifact: `outputs/scaling_fixed_density_postd8.json`.

#### Peak memory

Peak CUDA allocation for a **single forward pass**, hidden 64
(`scripts/benchmark_memory.py`), **post-D8, one A800**:

| N | HMMP (uncapped list) | HMMP (cap 2.5M) |
|---|---|---|
| 10,000 | 199.12 MB | 198.17 MB |
| 50,000 | 1014.17 MB | 723.91 MB |
| 100,000 | 2207.70 MB | 694.13 MB |
| 200,000 | 5180.30 MB | 996.67 MB |
| 500,000 | 13064.96 MB | 2481.78 MB |
| 1,000,000 | 28082.88 MB | 4947.84 MB |
| **2,300,000** | **71416.82 MB** † | **11351.59 MB** |

† The uncapped 2.3M row **fails under the default caching allocator** (CUDA out of memory, 72.89 GiB
in use) and completes only with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Pre-D8 the same two
columns ended at **11794.97 MB** and **3780.78 MB**; D8 admits 2.6–4.3× more far interactions, so the
memory rose 6.1× and 3.0× respectively.

> **The capped and uncapped series are *different configurations* and must not be read as one
> function of $N$.** The cap is what the single-device 2.3M forward passes used.
>
> The uncapped series no longer sits comfortably inside one 80 GB device at 2.3M — it is inside it
> only just, and only under `expandable_segments`. The capped series is the one with real headroom.
> Either way the operator's **interaction-list memory** is the binding constraint that an
> O(N²) method cannot meet, and it is met here. That is a **feasibility** statement, **not an
> accuracy** statement — the exact-force agreement above is measured at $N=2{,}000$. Also,
> these are `no_grad` **forward-pass** numbers and must not be read as a training budget.

**Both series above are post-D8 and both artifacts are committed** (`outputs/scaling.json`,
`outputs/memory_hmmp_2M3_{capped,uncapped}_postd8.json`); the earlier note saying they were not is
superseded and is kept in §6.

#### What these tables are not

The time table, the memory tables and the opening-angle error curve measure three different
quantities and must not be combined into a single curve. **None of them is a full-simulation
wall-clock**, and no such number is reported: the operator's cost inside a production loop
depends on how often the particle set changes, and therefore how often the cached tree and
interaction list must be rebuilt, which has not been benchmarked. The caching result is a
statement about repeated calls on a **static** particle set — which also means the operator is
not adaptive: any change to the positions invalidates the tree.

### 3.9 Opening-angle and scaling sweep (real measurements, CPU)

The two panels of the sweep figure are regenerated locally rather than embedded here. Run
`python scripts/scaling.py && python scripts/make_figures.py`; the second script writes
`outputs/figures/fig1_left.pdf` and `fig1_right.pdf` alongside the other result artifacts.

- *(left)* the measured relative force error **falls monotonically** as the opening angle is
  tightened — **0.0032450, 0.0014542, 0.00077348, 0.00047959, 0.00028759, 0.00018170** (post-D8;
  the pre-D8 run gave **0.0312507, 0.0116907, 0.0055946, 0.0032196, 0.0020573, 0.0014014**, i.e.
  9.6× worse at the loosest setting, and this paragraph quoted those stale values until 2026-09-21;
  `docs/PROVENANCE.md` §2 carries that pair) —
  with a geometric comparison curve drawn alongside. **Note what this does and does not show:** the
  multipole truncation is held fixed at **monopole only** (`use_quadrupole=False`) throughout,
  so this measures the **opening-angle** dependence, not the multipole-order dependence, and
  the comparison curve is a **scaling proxy**, not Proposition 3.1 evaluated with realised
  constants. The swept axis is *not* multipole order `p`; §6 records why that earlier reading was
  wrong. The genuine multipole-order dependence is measured
  separately by `scripts/sweep_multipole_order.py` (see §3.4 above).
  The artifact stores this $\theta$-sweep under the key `error_vs_order` although $\theta$ is
  the swept variable; the misnomer is flagged in `docs/PROVENANCE.md`.
- *(right)* HMMP forward time grows **far slower than the exact O(N²) force**, which becomes
  intractable beyond a few thousand nodes. It is **not** accurate to call it near-linear: on the
  benchmark family used here the admitted far-interaction count grows 71× while $N$ grows 20×, and
  the manuscript no longer quotes a complexity class. See §3.8 *Forward-pass time*.

---

## 4. Reproduce

### Installation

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

Then `pip install -e .`, and go to *Quick start* below; every number reproduces from `scripts/` at the
tag named under *Reproducing the paper*.

### Quick start (small-scale smoke, CPU)

```bash
# 1. Generate a small synthetic cosmic density field + graph
python scripts/generate_data.py --n 5000 --out outputs/synthetic/n5000

# 2. Train on the synthetic field (a few epochs, pipeline smoke test only).
#    Writes outputs/results.json by default -- the file step 3 reads.
python scripts/train.py --config configs/train_small.yaml

# 3. Reproduce the θ-sweep and scaling figures from committed measurements
python scripts/make_figures.py --scaling outputs/scaling.json --results outputs/results.json

# 4. Reproduce the two headline operator measurements
python scripts/exact_nbody.py --opening-mode com   # rel 0.001996, cos 0.999998 at N=2,000
python scripts/sweep_multipole_order.py --opening-mode com   # ratio * theta = 2.374879 +- 0.117030
```

### Real-cosmology operator workflow

```bash
# 0. Fetch the CAMELS snapshot first: data_cache/ is git-ignored, so a fresh clone has no data
#    and every command below will fail with a missing-file error until this has run.
python scripts/download_camels.py            # see --help for the snapshot/selection options

# Exact N-body agreement on a CAMELS subsample (N=2,000, theta=0.5, eps=1e-4).
# NOTE: the flag is --npz, and the particle count is --n. There is no --snapshot / --max-particles.
python scripts/exact_nbody.py --npz data_cache/snapshot_014.hdf5 \
  --n 2000 --theta 0.5 --softening 1e-4 --opening-mode com

# Multipole-order (p) x opening-angle (theta) grid against the exact sum.
# NOTE: this script takes NO data input -- it is measured on controlled synthetic lognormal
# clouds (`tab:ordersweep`), which is why the README scopes that result to synthetic data.
python scripts/sweep_multipole_order.py \
  --n-list 2000 8000 32000 --theta-list 0.15 0.20 0.25 0.30 0.40 0.50 0.60 --opening-mode com

# The same sweep on the real snapshot (this one DOES read the npz):
python scripts/sweep_multipole_order_tidal_camels.py --npz data_cache/snapshot_014.hdf5

# Forward-time scaling and the opening-angle error sweep.
python scripts/scaling.py

# Peak-memory scaling to 2.3M. NOTE: --scales is a comma-separated string (there is no --n-list),
# and the cap is --max-interactions. The paper's two committed artifacts are
# outputs/memory_hmmp_2M3_capped.json and ..._uncapped.json -- write those names with --out.
python scripts/benchmark_memory.py --npz data_cache/camels_2M3.npz \
  --scales 10000,50000,100000,200000,500000,1000000,2300000 --max-interactions 2500000 \
  --out outputs/memory_hmmp_2M3_capped.json
python scripts/benchmark_memory.py --npz data_cache/camels_2M3.npz \
  --scales 10000,50000,100000,200000,500000,1000000,2300000 \
  --out outputs/memory_hmmp_2M3_uncapped.json
```

See [`scripts/exact_nbody.py`](scripts/exact_nbody.py),
[`scripts/sweep_multipole_order.py`](scripts/sweep_multipole_order.py),
[`scripts/scaling.py`](scripts/scaling.py) and
[`scripts/benchmark_memory.py`](scripts/benchmark_memory.py) for full CLI options.

### Reproducing the paper

See [`docs/PROVENANCE.md`](docs/PROVENANCE.md) for the authoritative map from every number in
the paper to the artifact that produced it — including the artifacts behind the withdrawn
density-reconstruction experiments.

**Pinned code version.** Every number reported in the paper was produced from the state
tagged **`v1.7-paper`** — the same tag `paper.tex` cites:

```bash
git checkout v1.7-paper     # exact code that produced the reported numbers
pytest tests/ -q            # 81 pass, 1 skip: the full CPU suite at this tag
```

Use that tag (not `main`) if you are trying to reproduce a specific number, since later
commits may add analyses on top. The older `v1.0-paper` and `v1.1-paper` tags predate defects
D6 and D8 and must not be used for any number in this paper; **`v1.2-paper` predates the post-D8
cost re-measurement, the corrected real-data order-shift numbers and the real-data gradient
experiment**, so it must not be used for those three.

`tests/test_camels_adapter.py` needs `h5py` and `hdf5plugin` from the optional `[all]` extra; it
skips itself when they are absent rather than failing collection, so `[dev]` alone runs the rest.

**Which script reproduces which result.** This is the manuscript's own map (Appendix, "Script →
result"), so a reader can regenerate a specific table rather than only the headline numbers:

| Paper result | Script | Committed artifact |
|---|---|---|
| `tab:exact` — exact N-body, $N{=}2{,}000$ | `scripts/exact_nbody.py` | `docs/provenance/artifacts/exact_nbody_fixed.json` — this holds the quoted **complete-operator** `0.001996` / `0.999998`. Note `outputs/exact_nbody.json` holds the **far-field-only** pair `0.019235` / `0.999815`, a different (weaker) quantity; an earlier revision of this map pointed `tab:exact` at that file |
| `tab:sampled` — sampled validation to 2.3M/16.7M (force **and** Jacobian) | `scripts/exact_nbody_sampled.py`, driven by `scripts/rerun_sampled_validation.sh`; run with and without `--quadrupole` | `docs/provenance/sampled_validation/exact_sampled_fixed_{,quad_}n*_q*.json` |
| `tab:ordersweep` — the 21-cell order sweep, and the $\theta{=}0.70$ breakdown | `scripts/sweep_multipole_order.py` | `outputs/multipole_order_sweep.json` |
| The **tidal** order shift | `scripts/sweep_multipole_order_tidal.py` | `outputs/multipole_order_sweep_tidal.json` |
| The same on the real snapshot (the two tables of the order section; the opening-criterion appendix with `--opening-mode surface`) | `scripts/sweep_multipole_order_tidal_camels.py` | `outputs/order_sweep_tidal_camels_n*_leaf8.json` |
| The eigen metrics: class-flip rates, principal-axis misalignment | `scripts/eval_tidal_eigenmetrics.py` | `outputs/e2_eigen_camels_*.json` |
| Aggregate-versus-per-interaction level of the order constant | `scripts/diagnose_aggregate_vs_percell.py` | `outputs/agg_vs_percell_*.json` |
| The bound's constants (vs finite differences) and the bound vs the measured remainder | `scripts/_hessian_constant.py`, `scripts/error_law_bound.py` | `outputs/` + `docs/provenance/artifacts/` |
| The **at-scale** bound verification (float64) | `scripts/error_law_bound_sampled.py` | `docs/provenance/artifacts/bound_f64_*.json` |
| Self-certification, both families (the measured failures) | `scripts/selfcertify_surplus.py`, `scripts/selfcertify_order_operator.py`, `scripts/selfcertify_operator.py` | see `docs/PROVENANCE.md` |
| Forward-pass time and the opening-angle error curve | `scripts/scaling.py` | `outputs/scaling.json` |
| Peak-memory tables (2.3M; and the capped 16.7M row) | `scripts/benchmark_memory.py` | `outputs/memory_hmmp_2M3_{capped,uncapped}.json`, `docs/provenance/artifacts/memory_postd8_capped_16M7.json` |
| The manuscript's two included figures | `scripts/make_paper_figures.py` | `figures/fig_error_vs_N.pdf`, `figures/fig_mean_vs_worst.pdf` |

> **"Reproduced" means agreement at the quoted precision, not bit-identity.** The far field is
> accumulated with `index_add_` on the GPU, whose reduction order is not fixed. Measured on three
> identical 2.3M runs: the $p{=}0$ statistics agree to ${\sim}10^{-7}$ relative (float32 round-off),
> while the $p{=}1$ statistics vary at the ${\sim}0.4\%$ level — larger only because the error being
> measured is $\sim3\times$ smaller, not because the quadrupole path is unstable. Both are well below
> the query-sampling uncertainty (1.2–1.7%), which is the spread the paper quotes.

> **On `docs/REPRODUCTION.md`.** A guide by that name exists in the development tree but is **not
> part of this release**. It predates the withdrawal recorded in §6, still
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

---

## 5. Repository map

```
src/laniakea_hmmp/
├── data/        # synthetic generator + public data adapters + graph construction
├── models/      # barnes_hut (octree+multipole), gravity (message fn), hmmp (operator), baselines, losses
├── evaluate/    # power spectrum, topological distance, permutation significance
├── train/       # trainer, evaluator, CLI
├── viz/         # paper-figure plotting
scripts/         # entry-points (see "Reproducing the paper" for the full script -> result map):
                 #   exact_nbody, exact_nbody_sampled, sweep_multipole_order,
                 #   sweep_multipole_order_tidal[_camels], eval_tidal_eigenmetrics,
                 #   scaling, scaling_fixed_density, benchmark_memory, generate_data,
                 #   make_figures, make_paper_figures,
                 #   download_camels, rerun_sampled_validation.sh
configs/         # yaml configs for small / mid / full-scale runs
tests/           # unit + smoke tests (CPU-friendly)
docs/            # DERIVATION.md (proof notes), PROVENANCE.md (number -> artifact map),
                 #   CHECKS.md (what is verified, and the open items),
                 #   and point-in-time working records (VENUE_DECISION.md,
                 #   ERRATA_FORMULAS.md, DEFECT_D8_cell_centres.md), plus
                 #   docs/provenance/ -- ~190 committed run logs and result JSONs
figures/         # the two PDFs the manuscript includes, plus figure-generator outputs
paper.tex        # THE manuscript, and the single source of truth for every measured number
appendices.tex   # the appendices; shared by both venue builds (paper.tex \inputs it)
bib_ml.tex       # ICML-only bibliography, used solely by the derived paper_icml.tex
paper_icml.tex   # DERIVED from paper.tex by scripts/make_icml_version.py -- never edit by hand
```

### Naming: Laniakea-HMMP, and what it does not mean

**The operator and the manuscript are called Laniakea-HMMP, and that is the only name either uses.**
It is a proper noun for this codebase, and it is **not** about the Laniakea Supercluster: the name comes
from an earlier project of the author's in which supercluster catalogues did play a role, and the
operator inherited it. Nothing in this repository's results depends on that. The operator consumes
particle positions and masses; the at-scale data are CAMELS dark-matter snapshots; no supercluster
catalogue enters anything in the paper.

This was a reviewable point, and we considered renaming to `Diff-BH` to remove the ambiguity. We kept
the name for one reason: renaming the *paper* while the *code* keeps `laniakea_hmmp` would replace one
mismatch with another, and renaming the code as well would invalidate every revision tag
(`v1.0`–`v1.5`) and the paths recorded in ~190 committed logs. A tag that no longer resolves is a worse
defect than an inherited name. The reviewer's own condition was satisfied either way — rename it, *or*
say in one sentence what it has to do with the cluster — and `paper.tex` §1 now carries that sentence.

> **⚠️ The operator has no periodic boundary conditions.** Every force here treats the box as
> isolated — no periodic images, anywhere in `models/`. In the CAMELS box the field of the mean
> density (the `k=0` mode a periodic solver drops) is **2.3× the peculiar field**, so the isolated
> total is dominated by a term periodic codes do not carry. Its gradient is a constant isotropic
> tensor, so the *tidal* results shift only by a constant trace and the bound is unaffected — but
> the *force* is not. Use a mesh solver or add the images if you need periodic forces. Found while
> building the PM baseline, now disclosed in `paper.tex` §6.

> References to the actual **Laniakea Supercluster** are a different thing and are untouched:
> `scripts/fetch_laniakea_galaxies.py` and the "Laniakea galaxy fetch" adapter genuinely fetch
> supercluster catalogues, and the withdrawn 3.2σ Laniakea-flow claim in `docs/PAPER_CLAIMS.md`
> is a supercluster claim that was withdrawn. Neither is part of any result in the paper.

---

## 6. Corrections and retractions

Consolidated here so that the sections above read as findings rather than as an audit trail. Per-table
caveats that decide how a number should be read are still stated where they arise; what this section
holds is the record that cuts across tables. Seven defects found in our own code are disclosed in the
manuscript's appendix **App. H** ("Disclosed defects and provenance") and summarised below; every
number in §1–§5 is post-correction unless an entry here says otherwise. Negative results are reported
as they were measured rather than omitted — the three findings in §1 are three of them.

### Dated corrections

**Correction (2026-09-15) — the exact-N-body table.** It previously carried the **pre-D8** direction
cosine and the pre-D8 timing pair — i.e. it mixed a post-D8 force error with a pre-D8 cosine *in
adjacent rows of the same table*, and it contradicted the status table. All four rows now quote
`paper.tex` (`tab:exact` and §4.1). The two stale values had been exempted from the number-sync check in
`scripts/_check_md.py` under the reason "the paper prints the relative force error for the same run
and does not print the cosine" — **that reason was false**: the paper prints the cosine, and prints a
different one. The exemption has been removed, and the superseded digits are deliberately **not**
reproduced in this file (they remain recoverable from `git log -p README.md`), so that the checker
keeps its guarantee: every high-precision number here is either in the paper, or exempted by a reason
that has been verified against the paper.

**Retraction of a sampling-uncertainty figure.** An earlier `0.2%` figure for the `p=0` force was a
**36× under-estimate** — three draws, at a configuration (`Q=2048`) the published rows did not use —
and has been retracted in the paper. The current figures, quoted against the sampled-validation table
in §3.2, are **1.2–1.7%** on the 2.3M rows and **2.0–7.3%** on the 16.7M rows, from eleven independent
query draws at `Q=1024`.

**The swept axis in the opening-angle figure.** Earlier versions of this README (and of the paper)
described the swept axis as "multipole order `p`", which was wrong: that figure holds the multipole
truncation fixed at monopole and varies $\theta$. The genuine multipole-order dependence is measured
separately (§3.4). The corrected scoping is stated next to the numbers in §3.9.

**An embedded figure that no script produced.** An earlier version of §3.9 embedded
`figures/fig1_summary.png`, a filename no script in this repository produces; the reference was
removed rather than left pointing at nothing. The two figures embedded in §1 are the files
`scripts/make_paper_figures.py` actually writes.

**The cost tables, pre-D8 (superseded pair).** The same forward-pass-time table was 0.205239 →
4.155135 s, a 20.245353× growth, and the two memory columns ended at **11794.97 MB** and
**3780.78 MB**. The defective tree admitted fewer far interactions and was therefore *cheaper*; the
geometry fix bought accuracy at a cost. Both pairs are kept beside the current tables in §3.8 and in
`docs/PROVENANCE.md` §2.

**The geometry correction is now reflected in the cost series (2026-09-17).** These two series were
the last part of the repository still carrying pre-D8 numbers; they were re-measured on one A800 on
2026-09-17, with the box source verified byte-identical to this checkout by `md5sum` first. Both moved,
and in the direction the defect predicts: the accurate tree admits more far interactions, so it costs
more. The before/after pairs are kept in §3.8 and in `docs/PROVENANCE.md` §2. Two artefacts of that
campaign are recorded rather than hidden: a box file named `scaling_postd8_box.json` was in fact
the **pre-D8** curve (renamed `scaling_legacy_geometry_box_cpu.json`), and the prescribed D8 gate
check did not run on the box because there is no `data_cache/` directory there.

### Superseded status note on the cost tables

**What is post-D8, and what is not.** Nearly everything, and the paper says so table by table. The
sampled validation (`docs/provenance/sampled_validation/exact_sampled_fixed_*`, with the superseded
pre-fix files kept beside them), the per-interaction bound verification
(`docs/provenance/artifacts/bound_f64_*`), the eigenvalue metrics of the paper's `tab:eigen`
("recomputed with the post-defect-D8 tree") and the capped memory series at 16.7M
(`docs/provenance/artifacts/memory_postd8_capped_16M7.json`) are all post-fix.

An earlier release of this file stated that "the exception is the two cost tables: the 2.3M
peak-memory and forward-pass-time series resolve to `outputs/memory_hmmp_2M3_*.json` and
`outputs/scaling.json`, which carry no post-D8 marker and are not part of this release, so a reader
cannot check their post-fix status here. The geometry correction changes the tree, so both will move.
`docs/PROVENANCE.md` §3.5 tracks them."

**That is superseded.** Both series were re-measured post-D8 on 2026-09-17 (see the entry above), and
both the new and the pre-D8 artifacts are committed — `outputs/scaling.json`,
`outputs/memory_hmmp_2M3_capped_postd8.json`, `outputs/memory_hmmp_2M3_uncapped_postd8.json`,
`outputs/memory_hmmp_2M3_capped.json`, `outputs/memory_hmmp_2M3_uncapped.json`,
`outputs/scaling_legacy_geometry_box_cpu.json`. The note is kept because the reasoning it records —
that a geometry fix invalidates a timing series — is the reason the re-measurement was run at all.

### The one withdrawn experiment

An earlier version of this work also reported a downstream **density-reconstruction** application —
per-particle log-density regression against graph baselines. **That entire application has been
withdrawn from the paper.** The cause is a target leak in the feature construction: the first node
feature was **bit-identical to the regression target**, and the second was a **global constant**
broadcast to every node, so every model in that comparison sat at or near the predict-the-mean floor
and the differences between them measured almost nothing. The defect is documented in
`docs/PROVENANCE.md` and in the "Disclosed defects and provenance" appendix of `paper.tex`.

**A later measurement makes the reason stronger than a leak** (defect D1c there): the target is a
deterministic function of the particles' *positions*, so the Bayes-optimal MSE of that regression is
**0**, not the $\sim0.032$ constant-mean floor the comparison used — a position-only
$k$-nearest-neighbour smoother that trains nothing reaches $2.6\times10^{-4}$, $58\times$ better than
the best operator run. The regression target is a deterministic function of the input positions, which
makes this benchmark ill-posed for a meaningful comparison, and therefore not merely a leak. With
leak-free features and a matched protocol the operator and a graph transformer are statistically
indistinguishable at $10^5$.

**Nothing reported in this repository depends on it**: the operator experiments take only **positions
and masses** as input, and their ground truth is the brute-force $O(N^2)$ sum itself, not a learned or
simulated target.

### Disclosed defects in our own code

**Seven**, labelled as in the manuscript's disclosed-defects appendix (**App. H**): **D1** / **D1b**
(the withdrawn application above), **D1c** (its target is circular), **D2** (the quadrupole far-field
term), **D6**, **D7** (an unread literature gap — since closed by obtaining and reading the document,
which bounds the potential only) and **D8**. D8 has
[its own section above](#35-a-geometry-defect-in-our-own-octree-1133-more-accuracy-for-free),
because it is worth 11–33× and cost nothing to fix.

### A cross-repository hazard, with the file that needs fixing

A sibling repository still cites the 500K reconstruction comparison against a Graph Transformer as
supporting evidence. **That comparison is withdrawn** (see the target-leak note above, and D1c).
Nothing in this repository asserts it; if the sibling is ever published, that citation has to be
removed.

The file is **`lumyn_v14\lumyn\docs\RESEARCH_DIRECTION.md`, line 48**, which rates it as its
**strongest** evidence: "500K 时优于 Graph Transformer（0.0277 vs 0.0320，t=−28.2）". Those are
**pre-D8** numbers. The leak-free probe does not supply a stable counter-ranking either: it has the
Graph Transformer ahead (`0.025726` vs `0.027378`), while the five matched seeds mix by statistic —
so it is not usable as counter-evidence; the pre-D8 numbers are the thing to remove. (The 2026-10-19
30-epoch console run that was briefly cited here came from the pre-fix copy whose `graph.py` still
used `log1p(true_density)`; it is withdrawn under `docs/provenance/withdrawn_pre_fix/` and is not
leak-free evidence.) This repository's post-D8 values are **`0.001996`** / **`0.999998`**. Fix that
line before the sibling is published.

### The 2026-10-20 leak-free completeness check

A full re-run after the feature fix is archived under
[`docs/provenance/leakfree_control/2026-10-20/`](docs/provenance/leakfree_control/2026-10-20/README.md):
100K with 3 seeds, 500K and 1M with 2 seeds each, a 30-epoch rerun, the leak-free arm of the A/B,
and the ceiling baselines. The point is not that the operator wins; the point is that **no
configuration wins both statistics**, at any size tested.

At 100K/100 epochs (3 seeds), the operator wins two of three seeds on each metric but the means
flip by statistic: test **0.030882** vs **0.031377** in its favour; held-out-at-best 0.030020 vs
**0.029230** and best-val 0.029659 vs **0.028815** against; power spectrum 0.039959 vs **0.026476**
against.

At 500K/1M (2 seeds each, 100 epochs; means):

| N | model | test MSE | power-spectrum error |
|---|---|---|---:|
| 500K | HMMP | **0.028733** | 0.182589 |
| 500K | Graph Transformer | 0.031969 | **0.015279** |
| 500K | ClusterGCN | 0.032288 | **0.000293** |
| 1M | HMMP | **0.026364** | 0.163590 |
| 1M | ClusterGCN | 0.032294 | **0.000351** |
| 1M | Graph Transformer | **OOM** (79 GiB) | — |

- 500K: HMMP wins test MSE by **1.11×** but loses the power spectrum by **12×** vs the
  transformer (0.182589 vs 0.015279); ClusterGCN's spectrum is 0.000293.
- 1M: HMMP wins test MSE by **1.22×** vs ClusterGCN (0.026364 vs 0.032294) but loses the power
  spectrum by **466×** (0.163590 vs 0.000351, nearly three orders of magnitude). The transformer
  OOMs at 1M, so that comparison is against ClusterGCN, not the transformer.

The ceiling on the same 100K split is the stronger statement: a training-free position-only kNN
gets val MSE **0.000672**, about 45–50× better than every GNN here (constant mean 0.033038;
linear on `[|v|, local_velocity_dispersion]` 0.015632). The target is essentially determined by
the input positions (D1c), so this table is a completeness record, not a capability ranking.

The pre-fix arm of the A/B (same seed, leaky `rho = true_density`) is under
`docs/provenance/withdrawn_pre_fix/` and is not leak-free evidence. This is the honest version of
the old "HMMP is first" memory: the leaky code, different seeds/metrics/instances, and a target
that is a function of the inputs.

### Documents that are not what they look like

- **`docs/PAPER_CLAIMS.md`** and **`docs/RERUN_PLAN.md`** are **superseded**, and both say so at the
  top. The first is an early empty template, replaced by `docs/PROVENANCE.md`; the second is the plan
  for the withdrawn density-reconstruction campaign and must not be executed.
- **`docs/ERRATA_FORMULAS.md`** and **`docs/DEFECT_D8_cell_centres.md`** are **point-in-time working
  records**, deliberately left out of the release alongside `docs/REPRODUCTION.md`. They are useful
  history, not current status — the D8 record in particular predates the re-measurements that
  superseded it.
- **`paper_icml.tex` / `paper_icml.pdf`** are **derived** artifacts, not a second manuscript.

### Which `.tex` is the manuscript

`paper.tex` (AASTeX `aastex631`, `\submitjournal{ApJS}`), which `\input`s the shared
`appendices.tex`. `paper_icml.tex` is **derived** from it by `scripts/make_icml_version.py` and is kept
as a *format* only — do not edit it, and do not read it as a second submission.

### Venue

**ApJS, plus an arXiv preprint** (astro-ph.IM, cross-listed cs.LG) — **one paper, not two**. The
publishers' own policies forced that: both forbid the work being under consideration elsewhere, so an
ApJS version and an ICML version can never overlap. The quotations are in
[`docs/VENUE_DECISION.md`](docs/VENUE_DECISION.md).

---

## 7. Limitations & honest status

Everything in this section is a limit, a scope restriction or a retraction that must be read before a
number from this README is quoted. The manuscript carries each of these in full — "Discussion and
Limitations" in `paper.tex` (`\label{sec:limits}`) and the appendices in `appendices.tex`.

### Where it stops — the boundaries

The order-ratio constant
(`ratio·θ = 2.374879 ± 0.117030`, 4.93% scatter) is measured on **synthetic clouds only**. On the real
CAMELS snapshot it is never constant: the force product varies by **1.6–1.9×** across the $\theta$
range (relative scatter 15.7% / 24.4% / 23.5% at $N=10^5/10^6/2.3{\times}10^6$), and the **tidal**
product degrades with $N$ until at **2.3M its scatter is 53.9%** — the size of the effect it is
supposed to describe — across an **8.1×** range of the product itself. What survives at every scale
and in all 21 real-data configurations is the **direction**: the $p{=}0/p{=}1$ error ratio exceeds one
everywhere (4.0–24.5 force, 1.4–12.1 tidal). The **first-derivative** remainder is **not** ours —
Dehnen (2002) has it; what is new here is one derivative higher.

### It is a bound, not a predictor

The bound is exact and validated; what the operator cannot do is *estimate its own error*. The naive
next-order surplus is not a bound (`0.60`–`0.74x` **below** the measured remainder, i.e. a lower bound
in disguise), and the surplus computed from the operator itself is honest at the median and wrong at
the worst node (**`8.5e5`**, §3.6). A mean is not a bound, and neither is a self-estimate — which is
why the paper proves the bound instead of estimating it. A practitioner who quotes this operator's
*mean* per-node accuracy is quoting the wrong column: worst/mean is **10.3–35.1×** (§3.7).

### The bound's own unverified parts

The multipole-order *dependence* is verified; the layer-count factor $(1-\beta^{K})/(1-\beta)$ and the
absolute constant $C_p$ are **not** — $C_p$ is not computable for a learned kernel, and no
bound-versus-measurement ratio is reported (§3.4).

### Measurements this README carries that are not traceable to a committed artifact

These are kept because they are real measurements with a stated scope, but they are **not citable as
paper results**.

**The sparse-versus-dense far-field table (from §2).** Measured on a 30k-node synthetic graph (CPU,
θ=0.5), reproduced with `python scripts/benchmark_farfield.py`:

| Quantity | Sparse far field | Dense `(N,K)` (old — **not a correctness reference**) |
|---|---|---|
| Interaction entries | 2,590,043 (**1.26%** of dense) | 206,280,000 |
| Far-field time | 0.221 s | 10.820 s (**~49× slower**) |

**Provenance of this table — it is README-only.** None of its three numbers appears in `paper.tex`
or `appendices.tex`, and **no artifact for them is committed** (they are not under
`docs/provenance/`). They come from `docs/REPRODUCTION.md`, a guide this release deliberately does
**not** ship (see §4). The script does run as invoked, so the table is
reproducible on demand — but it is background for the memory argument, not a paper result, and it
should never be cited as one.

One caveat about that table, so it is not misread: the script also prints
`sparse vs dense agreement: mean rel diff = 0.7260`. The "dense" column is a **legacy comparator
kept only to size the memory/time argument**, not a correctness reference — it applies the
opening test differently, so the two fields are not expected to agree. The accuracy reference is
the brute-force exact N-body comparison in §3.3, not this table.

**The far-field-only pair on a different footing (from §3.3).** At the same $N$ and $\theta$ the
monopole **far field alone** has mean per-particle relative error **0.041258** and mean
cosine **0.999254**. These come from a **different script** and use a **different error
definition** (a global norm ratio for the complete operator versus a per-particle mean for
the far field), so they are indicative rather than a like-for-like ablation. They are quoted
for one narrow point only: the exact near-leaf contribution, not the multipole order, is
what dominates the remaining error at shallow tree depth.

> **⚠️ Provenance gap on this one pair — reported but not yet traceable.** `docs/PROVENANCE.md` §2
> attributes these two figures to `outputs/_psweep_fixed_n2000.json` (the `p=0` row). **That pointer
> does not resolve:** the file is **not committed**, and the copy in the working tree holds keys
> `{n, theta, seed, softening, grid_n, orders, ratio_p0_over_p1}` — it has **no `far_field_*` key and
> does not contain the value `0.041258`**. Both figures are in the manuscript and in no committed
> artifact we can find, so treat them as **not yet traceable** and do not build on them.
>
> This is specific to this pair, not general: the same study's post-D8 artifact,
> `docs/provenance/artifacts/multipole_order_sweep_fixed.json`, **is** committed and does back
> `tab:ordersweep` (with the pre-fix variants kept beside it as `_legacy.json` / `_original_repro.json`).

**The traceability claim, stated once.** Every other number above is produced by a script in this
repository and is traceable to a committed artifact; `docs/PROVENANCE.md` maps each one to the script
and output file that produced it. The exception is the far-field-only pair directly above, which is
**not traceable to a committed artifact**. The cost tables used to be a second exception and no longer
are: they were re-measured post-D8 on 2026-09-17 and both the new artifacts and the pre-D8 ones are
committed. The fix moved them a lot — D8 admits **2.6–4.3× more far interactions** than the pre-fix
tree on the same cloud (`scripts/compare_d8_cost_ab.py`), and the memory figures rose **6.1×**
(uncapped) and **3.0×** (capped) as a result. That is the price of the accuracy in §3.5, and the two
belong together.

### What is not measured at all

- **Full-simulation wall-clock.** None is reported, and the time/memory tables must not be combined
  into one curve (§3.8). The operator's cost inside a production loop depends on how often the
  particle set changes and therefore how often the cached tree and interaction list must be rebuilt,
  which has not been benchmarked.
- **The tree-to-direct-sum crossover.** It is bracketed but not measured (§3.8). `docs/CHECKS.md` §3
  is the current list of open items, and the "Pre-submission open items" section at the end of this
  file records it alongside the submission logistics.
- **Adaptivity.** The caching result is a statement about repeated calls on a **static** particle set;
  any change to the positions invalidates the tree, so the operator is not adaptive.
- **Training.** The time and memory numbers are `no_grad` **forward-pass** numbers and are not a
  training budget.

### Small print that decides whether a number is comparable at all

- **The reported operator numbers do not all come from the same data.** The exact-N-body anchor, both
  multipole-order sweeps, the single-cell bound tests, the mean-versus-worst table and the VJP table
  are on **controlled synthetic lognormal clouds**; the at-scale validation, eigen metrics,
  conservation checks and opening-criterion study are on the real CAMELS `L25n256` snapshot (§2).
- **"Reproduced" means agreement at the quoted precision, not bit-identity** (§4).
- **The bound was measured in float64.** The same 2.3M run in float32 reports **2 violations** and
  `32.6x` looseness; float32 is not an option for the remainder (§3.1).
- **The order-ratio constant must be quoted per dataset**, and the tidal product's scatter at 2.3M
  (**53.9%**) is the size of the effect it describes (§3.4).
- **The momentum violation is structural**, not a coding defect: any method that replaces a cell by a
  point at its centre of mass has it (§3.7).
- **The withdrawn density-reconstruction application contributes nothing here** — the operator
  experiments take positions and masses only, and their ground truth is the brute-force sum itself
  (§6).
- **`docs/REPRODUCTION.md` is not part of this release** and carries pre-D8 numbers; where it and
  `docs/PROVENANCE.md` disagree, `docs/PROVENANCE.md` is authoritative (§4).

### Two defects this README reported, now fixed at the source

Both items below were wording or pointer defects rather than measurement errors, and both changed no
measured value. They are kept here, in the tense of a closed item, because the repair is part of the
paper's history and because the *first* one was found by a parenthetical in this file sitting unread
for several revisions — documenting a mismatch is not the same as fixing it.

- ~~**`paper.tex:618` rounds the VJP maximum up, and states its scope unconditionally.**~~
  **FIXED 2026-09-25.** The artifact value is `0.7747107442010578`, which to the column's two
  significant figures is **`0.77`**; the manuscript printed `0.78` in three places (`paper.tex` caption
  and table row, the §4.7 body sentence, and two spots in the appendix E3 text), all corrected. The
  absolute quantifier — "below one in every configuration we measured" — is now "below one in every
  $p{=}0$ configuration we measured", because the committed **`p=1`** sweep does contain one cell above
  one (`max = 1.0175398134131326`, `n_above_1 = 1`,
  `docs/provenance/artifacts/e3_sweep_fixed_summary_p1.json`). A check now enforces the table:
  `scripts/_check_vjp_table.py` compares all twenty printed values against the artifact and reports zero
  disagreements. No tag was bumped: no measurement moved (see `docs/CHECKS.md` item 24).
- ~~**`docs/PROVENANCE.md` §2 names an artifact that is not committed.**~~ **FIXED 2026-09-25.**
  Lines 103 and 105 attributed `tab:exact` to `outputs/exact_nbody_fixed.json`, a path that exists
  neither on disk nor in git (`outputs/` is gitignored and only partially tracked). Both rows now name
  `docs/provenance/artifacts/exact_nbody_fixed.json`, whose `complete_operator_rel_error` and
  `complete_operator_cosine` reproduce the paper's printed `0.001996` and `0.999998` to their last
  digit, and whose `exact_time_s` / `bh_time_s` are the source of `0.0795` s and `0.0758` s. One
  related row — the **pre-D8** `0.021419` — has **no** surviving artifact
  at all; that is now disclosed as *artifact not retained* in `docs/PROVENANCE.md` rather than implied
  by a dead path. `scripts/_check_provenance_paths.py` enumerates the remaining
  uncommitted-but-named artifacts so the rest can be closed deliberately.
- **The rest of `docs/PROVENANCE.md` §2 is still not path-clean, and this README now says so.**
  `scripts/_check_provenance_paths.py` reports 29 repository paths in that file that do not resolve, of
  which the `tab:exact` pair above were the two the manuscript's own numbers depended on. The remainder
  are of three kinds: paths into `outputs/` whose committed copy lives in `docs/provenance/artifacts/`
  (mechanically repointable), paths that are deliberately uncommitted (`data_cache/`, and runs the file
  itself labels "on instance only, not pulled"), and at least one row that needs a judgement call
  because the committed copy under the matching filename does **not** contain the quoted value
  (`multipole_order_sweep_tidal_fixed.json` vs the row's tidal ratio `1.774`). The script is a
  diagnostic, not a gate,
  precisely because the second category is legitimate. Tracked in `docs/CHECKS.md`.

---

## Pre-submission open items

**Not yet true, or not yet decided.** Recorded here so that no reader mistakes a plan for a result, and
so a future session does not have to rediscover them. These concern the **ApJS submission, not the
science** — every scientific claim in §1–§3 stands independently of them. Full detail in
[`docs/CHECKS.md`](docs/CHECKS.md), [`docs/VENUE_DECISION.md`](docs/VENUE_DECISION.md) and
[`docs/ERRATA_FORMULAS.md`](docs/ERRATA_FORMULAS.md):

| Item | State |
|---|---|
| **Data-availability clause** | **Decided: the public repository.** Deliberately **not yet written into `paper.tex`**, because the clause asserts that the repository *is* public and it is currently **private**. The order is: make it public, then write the clause — otherwise the manuscript ships a false availability statement, which is exactly the defect the covering letter was corrected for on 2026-09-15. |
| **Author identity and acknowledgements** | **Placeholders.** The manuscript carries `Anonymous Authors` and a commented `[AUTHOR-TO-FILL]` block, so it is not submission-ready in that respect. |
| **ApJS publication charges** | **Unverified.** The 2026 tier this manuscript falls into is an estimate and must be checked against the article-charges page; a waiver is requested during submission and is not guaranteed. |
| **Notation in the appendices** | **Pending.** One appendix bounds the remainder with the cell's geometric size `R_c`, while the second-order appendix uses the centre-of-mass-to-farthest-particle length. Same physical quantity, two symbols (`docs/ERRATA_FORMULAS.md` OPEN-2). |
| **The "classical 3.0" theta-power** | **No derivation and no citation** (`docs/ERRATA_FORMULAS.md` OPEN-1). It no longer appears in the paper, so this is a repository-level provenance gap rather than a manuscript one. |
| **`scripts/bridge_lumyn_critic.py`** | **Cannot run as committed** — its default path points outside this repository. It is the script behind one appendix measurement, so that measurement is reproducible only with the sibling project present. |

**The crossover is now measured** (N ≈ 6,000–8,000 on CPU; see *Forward-pass time* above), so it is no
longer the open scientific item. `docs/CHECKS.md` §3 is the current list.

---

## Citation

```bibtex
@misc{laniakea_hmmp,
  title  = {Differentiable Barnes--Hut Gravity: A Provable Second-Derivative Error Bound, and Its Validation at 16.7 Million Particles},
  author = {Laniakea-HMMP contributors},
  % `year` is deliberately absent: the manuscript carries no date, ApJS submission has not been
  % made, and a fabricated year is worse than none. Add it when the paper is accepted.
}
```

---

## References

Only verifiable, directly relevant references are listed. They are aligned with `paper.tex`'s
bibliography one-to-one: **the same 17 entries** (this list is alphabetical; the paper orders them by
citation). Anything that supported the withdrawn reconstruction application, or the ICML-era
machine-learning framing, has been removed from `paper.tex`'s bibliography — with one qualification
worth stating, because the file is still in the tree: **`bib_ml.tex` exists** and is used by the
*derived* ICML build `paper_icml.tex`, which is kept as a format (see
[`docs/VENUE_DECISION.md`](docs/VENUE_DECISION.md)). The ApJS manuscript does not cite it.

- Barnes, J. & Hut, P. (1986). A hierarchical O(N log N) force-calculation algorithm.
  *Nature*, 324, 446–449.
- Cheng, H., Greengard, L. & Rokhlin, V. (1999). A fast adaptive multipole algorithm in three
  dimensions. *Journal of Computational Physics*, 155(2), 468–498. **Read.** The classical FMM
  error analysis, and the most plausible place a pre-existing derivative bound could hide. It
  states the classical *potential* remainder — Theorems 2.1–2.4 give the remainders of the
  multipole expansion, the local expansion and the two translation operators, all for Φ, and
  Theorems 2.6–2.7 are exact rotation identities — and its numerical error column is an L₂ error in
  Φ. **No derivative remainder appears in it.** `docs/PROVENANCE.md` §4d item 6; `paper.tex` D7.
- Cui, Z. & Yang, L. (2024). A *p*-adaptive treecode solution of the Poisson equation in the general
  domain. *arXiv:2412.20434*. A systematic treecode error analysis used to choose the expansion order
  adaptively — cited in the paper's Related Work as the modern continuation of the classical error
  line, and the reason the novelty claim is scoped to derivatives rather than to error analysis.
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
