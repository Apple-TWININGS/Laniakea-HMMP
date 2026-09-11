# Laniakea-HMMP

**Hierarchical Multipole Message Passing on Cosmic Graphs for Scalable Universe-Scale Structure Reconstruction**

This repository contains the reference implementation, training/evaluation pipeline, and reproduction scripts for **HMMP** — a scalable graph-neural framework that embeds a Newtonian gravitational inductive bias into a Barnes–Hut multipole hierarchy, reducing message-passing complexity from O(N²) to O(N log N) while staying fully differentiable.

> **Reproducibility note.** Every number reported in the paper and below is measured on real
> CAMELS data and is traceable to a script in this repository. Negative results are reported
> as they were measured rather than omitted — including the cross-simulator zero-shot test,
> which **fails**: after z-scoring both fields, the Pearson correlation between prediction and
> target is **−0.0148** (n=50k) and **+0.0282** (n=100k), i.e. essentially none, and the raw
> prediction is **5–7.8× over-dispersed**. Correlations are measured directly on the saved
> arrays (`outputs/cross_astrid_da*_preds.npz`), not inferred from an MSE.

---

## Status

| Component | Status |
|---|---|
| Barnes–Hut octree + multipole moments (vectorised bottom-up) | ✅ implemented, unit tested |
| Sparse far-field interaction list (O(N log N) memory) | ✅ implemented, unit tested |
| Near-leaf direct sums (closes the middle-distance gap) | ✅ implemented, unit tested |
| Gravitational message function | ✅ implemented, unit tested |
| HMMP model (near + far field) | ✅ implemented, 41 tests passing |
| **Physical force vs exact N-body** | ✅ **rel = 0.019, cos = 0.9998** at $N=2{,}000$ (`scripts/exact_nbody.py`) |
| **CAMELS real-data adapter (GADGET/HDF5)** | ✅ implemented, unit tested |
| **Real-cosmology training (CAMELS L25n256 snapshot)** | ✅ **val_mse = 0.022539 +- 0.000262** (physics-injected, 200 ep, 2.3M, 5 seeds) |
| Node-sharded multi-GPU forward (`forward_node_range`) | ✅ verified shard==full on CPU |
| **Distributed all_gather/all_reduce framework (6-GPU, full interaction list)** | ✅ **2.3M full 136M interactions, val_mse = 0.025359** |
| Baselines (Graph Transformer, 3D U-Net, GraphSAGE, Cluster-GCN) | ✅ implemented |
| Losses (MSE / dynamics / topological) | ✅ implemented |
| Power spectrum / topological / permutation metrics | ✅ implemented |
| Synthetic + public data adapters (incl. Laniakea galaxy fetch) | ✅ implemented |
| **2.3M-node full-scale run on A800** | ✅ **done** — physics-injected 200 ep val_mse = **0.022539 +- 0.000262** (5 seeds) |

> **Real, reproducible results are measured on the CAMELS `L25n256` dark-matter
> snapshot** (`snapshot_014.hdf5`, Planck-like cosmology, box 25 Mpc/h). See the
> "Real-cosmology results" section below. The bundled synthetic generator remains for
> smoke tests / ablation only.

---

## Motivation

Classical N-body simulations reconstruct cosmic structure but pay O(N²) force-computation cost and carry systematically known approximations (force softening, finite time-stepping). HMMP replaces the pairwise force sum with a *differentiable* Barnes–Hut multipole expansion and learns corrections to these systematics from data.

Two core ideas:

1. **Multipole acceleration, but differentiable.** Rather than a fixed force law, the far-field contribution is a multipole-approximated, learnable message from octree cell centers.
2. **A conditional error bound.** A Proposition bounding the multipole-vs-exact message-passing gap is derived in `docs/` and verified empirically.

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

**Measured on a 30k-node graph (CPU, θ=0.5):**

| Quantity | Sparse far field | Dense `(N,K)` (old) |
|---|---|---|
| Interaction entries | 2,590,043 (**1.26%** of dense) | 206,280,000 |
| Far-field time | 0.135 s | 9.31 s (**~69× slower**) |

The default far field uses a **single-pole** (monopole) multipole. The quadrupole term is off
by default (`--quadrupole` to enable). A previously-coded quadrupole term was **wrong**: it
used the wrong radial power ($1/r^{3}$ instead of $1/r^{4}$), dropped the $(D\hat r)$ term,
and applied the untraced second moment rather than the traceless quadrupole tensor, so it
*inflated* the far field (~2× error) instead of refining it. That term has since been
**corrected** in `src/laniakea_hmmp/models/hmmp.py` and is now pinned against the analytic
two-mass expansion by `tests/test_quadrupole_physics.py`. No density result uses it — every
reconstruction run is `p=0` — it is exercised only by the multipole-order study
`scripts/sweep_multipole_order.py`.

**Reproduced Figure 1 (real measurements, synthetic field, CPU):**

- *(left)* the measured relative error **falls from 3.1% to 0.14%** as the opening angle is
  tightened along the sweep index $s=1..6$ ($\theta=\max(0.05, 0.7/(1+0.5s))$), with the
  geometric comparison curve $(R/r)^{s+1}$ always above it. **Note what this does and does
  not show:** the multipole truncation is held fixed at **monopole only**
  (`use_quadrupole=False`) throughout, so this measures the **opening-angle** dependence, not
  the multipole-order dependence. Earlier versions of this README (and of the paper)
  described the axis as "multipole order `p`", which was wrong. The genuine multipole-order
  dependence is now measured separately by `scripts/sweep_multipole_order.py`: over 21
  $(N,\theta)$ settings with $\theta\in[0.15,0.60]$ the ratio of complete-operator force
  errors between $p{=}0$ and $p{=}1$, multiplied by $\theta$, is
  **$1.171843\pm0.064655$** (relative scatter $5.5174\%$) — i.e. proportional to $1/\theta$,
  the $(R/r)$ scaling Proposition 3.1 predicts. Above $\theta=0.7$ the centre-of-mass opening
  criterion admits cells overlapping the query particle and the expansion breaks down
  entirely; see the Limitations section of `paper.tex`.
- *(right)* HMMP forward time scales **near-linearly** (O(N log N)) while the exact
  O(N²) force becomes intractable beyond a few thousand nodes (marked NaN).

Regenerate with `python scripts/scaling.py && python scripts/make_figures.py`.

**Reproduced Figure 2 & 3 (real small-scale training, synthetic field, CPU):**

- *(Figure 2)* reconstructed vs target power spectrum, using a fixed CIC
  deconvolution (`sinc^3`, not the previous over-corrected `sinc^6`).
- *(Figure 3)* sorted-density / topology comparison of the loss landscape and the
  target density field.

> **Caveat (honest):** Figure 2/3 above are produced on the bundled **synthetic**
> field at **N=3000, 50 epochs** (`python scripts/make_dataset_figures.py`). They
> demonstrate the full pipeline and a **converged MSE (~0.05)** and a power
> spectrum that broadly matches the target, but there is still **a small residual
> mismatch at low k** (large scales) due to limited size/epochs on CPU. These small-scale
> figures demonstrate the pipeline; the main paper results use the real CAMELS snapshot
> at 2.3M nodes (see `docs/REPRODUCTION.md`).

Regenerate with `python scripts/make_dataset_figures.py --n 3000 --epochs 50`.

---

## Real-cosmology results (CAMELS L25n256)

### Headline achievements (measurable, reproducible)

1. **A scalable distributed HMMP framework that runs the FULL 136M-entry Barnes–Hut
   interaction list (no truncation) on multiple GPUs.** `scripts/train_real_dist.py`
   shards the node set across ranks, `all_gather`s node features, `all_reduce`s the
   physical far/near field, and synchronises gradients manually (no DDP). This is a
   real multi-GPU cosmic-graph GNN over a full **2.3M**-node snapshot.
2. **Reconstruction on 2.3M real CAMELS dark matter:** `val_mse = 0.025694 +- 0.000422`
   (pure multipole, 100 ep, 4 seeds) with `power_spectrum_error = 0.1712 +- 0.0158`; the
   physics-injected variant reaches `0.022539 +- 0.000262` over **5 seeds** — better on
   5/5 seed pairs (sign test p=0.0312) and **4.3x more seed-stable**, though the paired
   t-test at n=5 does *not* reach significance (t=-2.269, df=4, p≈0.086). We claim **no**
   `P(k)` winner: see the `P(k)` note under the table.
3. **Full-interaction 2.3M / 6-GPU run:** `val_mse = 0.025359` (136M full interaction
   list, exact all_gather GNN, no truncation).

### Reconstruction results (real CAMELS dark matter)

| #particles | GPUs | interaction | epochs | val_mse | power_spectrum_error |
|---|---|---|---|---|---|
| 2.3M | 4 GPUs | physics-injected Sparse-Transformer | 200 | **0.022539 +- 0.000262** (5 seeds) | 0.260019 +- 0.017596 (n=3) |
| 2.3M | 4 GPUs | pure multipole HMMP | 200 | 0.023759 +- 0.001126 (5 seeds) | 1.815047 +- 1.828808 (n=5) |
| 2.3M | 1 GPU | pure multipole HMMP | 100 | 0.025694 +- 0.000422 | 0.1712 +- 0.0158 |
| 2.3M | **6 GPUs** | **full (136M)** | 100 | **0.025359** | — |
| 2.3M | 4 GPUs | hidden=256 | 100 | 0.025888 | — |
| 2.3M | 1 GPU | capped + cosine | 100 | 0.025244 | — |
| 2.3M | 1 GPU | **ensemble of 4** (pure multipole, capped) | 100 | 0.0247 | — |
| 1.0M | 1 GPU | full (88M) | 100 | 0.0544 | — |

> **`P(k)` is per-configuration, and we claim no winner.** Earlier versions of this table
> repeated `0.1712 +- 0.0158` on every row, which was wrong — that value belongs to the
> **pure multipole, 100-epoch, 4-seed** configuration only. At matched 200 epochs the
> physics-injected row has the better `P(k)` mean *and* median (0.260019/0.258119 against
> 1.815047/1.731560), but the pure-multipole values span 0.1968–4.6292 (a **23.5x** range)
> while the physics values span only 1.14x. Because `power_spectrum_error` is an **unbounded**
> RMS of log10 ratios, a single badly predicted k-bin dominates a configuration's whole score,
> so that mean ordering reflects a heavy tail rather than a consistent difference between the
> operators. The reproducible statement is stability: the physics arm's `P(k)` varies by
> **6.8% across seeds against 100.8%** for the pure arm.

> **Ensemble note.** The `0.0247` row is a four-seed prediction ensemble of the *pure
> multipole, 100-epoch, capped* configuration (whose single seeds average `0.02495`); we
> report it only as an ablation of that earlier configuration, not as the headline result.
> **Provenance caveat:** the four member runs are committed (`outputs/tr0-tr3.json`) but the
> per-seed prediction arrays were not saved, so `0.0247` itself cannot be re-derived from the
> repository without re-running those members.

### Baseline comparison: HMMP vs Graph Transformer / Cluster-GCN / U-Net / GraphSAGE

Held-out val MSE (10% of nodes), mean +- std over seeds. Identical protocol (100 epochs,
same graph/split/target/budget, no per-baseline tuning) at hidden=128 / 3 layers, **except the
2.3M column, where capacity is reduced to hidden=64 / 2 layers because the baselines run out of
memory at the full configuration**. That reduction is applied to *every* method in the column,
HMMP included, so the column stays matched; HMMP is the only method that would not have needed
it.

| Scale | HMMP | Graph Transformer | Cluster-GCN |
|---|---|---|---|
| 100K (5 seeds) | 0.029992 +- 0.000844 | **0.028845 +- 0.002508** | 0.032150 +- 0.000786 |
| 500K (3 seeds) | **0.027750 +- 0.000087** | 0.032013 +- 0.000156 | 0.032436 +- 0.000076 |
| 1M (3 seeds) | **0.027722 +- 0.000376** | 0.032138 +- 0.000340 | 0.032413 +- 0.000203 |
| **2.3M (3 seeds, reduced capacity)** | **0.026257 +- 0.001504** | 0.032219 +- 0.000101 | 0.032322 +- 0.000117 |

- **At the full 2.3M configuration HMMP is the only one of the three that trains at all** on a
  single 80 GB GPU: it peaks at 69.77 GB, while Graph Transformer exhausts the device and
  Cluster-GCN reaches 65.11 GB before failing. Measured by `scripts/probe_training_step.py`,
  which records a failure as a result rather than dropping it.
- **At 500K HMMP is significantly better than both** — paired t = -33.06 vs Graph Transformer,
  -51.24 vs Cluster-GCN (df=2, critical 4.303). At 1M the same ordering holds (t = -179.68 and
  -38.21), and **at 2.3M the lead is largest** — 0.005962 and 0.006064 (t = -7.27, -7.34).
- **At 100K, HMMP beats Cluster-GCN (5/5 seeds, t = -7.89) but is not distinguishable from
  Graph Transformer** (t = +1.48 against a critical 2.571), which has the better nominal mean
  there.
- **The ordering crosses over and then stays crossed**: HMMP improves monotonically with scale
  (0.029992 -> 0.027750 -> 0.027722 -> 0.026257) while Graph Transformer degrades
  (0.028845 -> 0.032013 -> 0.032138 -> 0.032219) and Cluster-GCN is flat. Consistent with the
  design intent of an explicit long-range multipole operator; reported as a measured trend
  across four scales, not a proven mechanism.
- **Stability is comparison-specific, and at 2.3M it reverses.** HMMP is ~3.0x more seed-stable
  than Graph Transformer at 100K and ~1.8x at 500K, but Cluster-GCN is marginally tighter than
  HMMP at 500K (0.000076 vs 0.000087), and at 2.3M HMMP is the *least* stable (0.001504 vs
  0.000101 / 0.000117) — because it is the only method whose 2.3M result still moves with the
  seed. The others have saturated.
- **3D U-Net and GraphSAGE are bimodal and are not averaged.** U-Net at 500K: 0.4906 / 0.0420
  / 0.4895 — the 0.0420 run genuinely converged at epoch 4 (its all-node MSE was also 0.042
  there) and then diverged to 0.490. GraphSAGE at 500K: 32.26 / 32.27 / 69.32, and it diverges
  even at n=800 (val 636 / test 1918). Averaging U-Net would give 0.341 +- 0.259 — a standard
  deviation larger than the mean, i.e. a meaningless statistic.

> **Metric naming.** `best_val_mse` in the JSONs is the held-out (10%) number and is what all
> comparisons use. The `test_mse` field is MSE over **all** nodes (90% train + 10% val) — a
> fit-quality number, *not* a held-out test metric.

> **A disclosed bug (fixed).** Until 2026-09-11 neither training script seeded torch, so
> `--seed` controlled neither model initialisation nor the train/val split; runs with the same
> seed were not reproducible and the earlier "3 seeds" were in fact arbitrary runs. Both
> scripts now seed torch before model construction and split generation.

**Scaling (measured, `scripts/scaling.py`):** HMMP forward time grows 20.3x for a 20x
increase in nodes (0.205 s at 1K -> 4.155 s at 20K), versus 400x for an O(N^2) method. At the
main scale (2.3M nodes, full 136M interaction list) a training epoch takes ~54 s on
4xA800 (200 epochs ~ 3 h).

**Memory, extended to the main scale (measured, `scripts/benchmark_memory.py`):**

| N | HMMP (uncapped list) | HMMP (cap 2.5M) |
|---|---|---|
| 10K | 0.160 GB | 0.160 GB |
| 50K | 0.666 GB | 0.636 GB |
| 100K | 0.792 GB | 0.671 GB |
| 200K | 1.059 GB | 0.730 GB |
| 500K | 2.252 GB | 0.998 GB |
| 1M | 4.821 GB | 1.652 GB |
| **2.3M** | **11.795 GB** | **3.781 GB** |

> **The full 2.3M interaction list fits on ONE 80 GB GPU** (11.8 GB peak forward pass;
> 200K -> 2.3M is 11.5x the nodes for 11.1x the memory, fitted exponent b = 0.99, below the
> N log N prediction of 1.09). **But these are `no_grad` forward-pass numbers and must not be
> read as a training budget** — training adds gradients and AdamW state, which is why the
> full-list training runs are distributed across 4 GPUs.

> **Honest note:** the best `val_mse` (`0.022539`) comes from the **same HMMP framework** with
> the node update augmented by physics-injected sparse attention (200 epochs). At equal
> epochs the pure multipole update gives `0.023759`. Physics injection is better on **5/5
> seed pairs** (mean difference -0.001220, a ~3% reduction; sign test p=0.0312) but the
> paired t-test at n=5 does **not** reach significance (t=-2.269, df=4, crit 2.776,
> p≈0.086), so we report both tests and claim neither more strongly than that. The
> difference we *can* state robustly is variance: the physics arm's five-seed std is
> `0.000262` against `0.001126`, i.e. **4.3x tighter**. Even the worst physics seed
> (`0.023005`) is below the four-seed ensemble of the earlier weak config (`0.0247`), so the
> gain is not from seed count.

> **Baseline tuning protocol (and its limits):** all baselines share the same graph, split,
> target and budget (AdamW lr 1e-3, wd 1e-4, clip 1.0, 100 epochs, hidden=128/3 layers, no
> scheduler, no early stopping). **No per-baseline tuning was performed.** GraphSAGE did not
> converge and 3D U-Net is not competitive under that shared budget, so both are flagged as
> *not tuned* and **excluded from the head-to-head ranking**; the ranking rests on
> HMMP / Graph Transformer / Cluster-GCN. Full protocol: `paper.tex` Appendix C.

> **We ran the learning-rate search that the "nobody was tuned" protocol invites.** The
> obvious objection is that "symmetric" is not the same as "well-tuned". So we searched
> `lr ∈ {3e-4, 1e-3, 3e-3}` at 100K with everything else fixed
> (`outputs/lrsweep_lr{3e4,1e3,3e3}.json`). Three measured results:
>
> 1. **Learning rate does not rescue GraphSAGE or 3D U-Net.** Their val MSE is *bit-identical*
>    across all three rates — 3D U-Net gives `0.4864298701286316` and GraphSAGE
>    `32.22795486450195` in **every** run, with best val epoch = 1 in all six cases. A learning
>    rate cannot change a quantity that is independent of it: both collapse to a constant
>    prediction and never recover. That is the direct answer to "why not tune them too".
> 2. **Tuning does not overturn the HMMP–Transformer ordering either.** HMMP beats Graph
>    Transformer at *every* rate: 0.028824 vs 0.030179 (3e-4), 0.030340 vs 0.030875 (1e-3),
>    0.028877 vs 0.030252 (3e-3).
> 3. **Our own default is not optimal on this grid** and we say so: HMMP's default 1e-3 gives
>    0.030340 while 3e-4 gives 0.028824 — the shared protocol costs HMMP 0.0015 at 100K. We
>    still report at the shared setting, since quoting HMMP at its best rate while every
>    baseline stays at the default would be exactly the asymmetry this note exists to rule out.

**Power spectrum residual (real CAMELS):**

![HMMP power spectrum residual on real CAMELS data](figures/pk_residual_power_spectrum.png)

Regenerate with:
```bash
python scripts/train_real.py --snapshot data_cache/snapshot_014.hdf5 \
  --max-particles 4000 --grid-n 48 --epochs 40 --out outputs/real_results.json
```

**Far-field error vs opening angle and scaling (Figure 1, real measurements):**

![Figure 1: error vs order and scaling](figures/fig1_summary.png)

Regenerate with `python scripts/scaling.py && python scripts/make_figures.py`.

**Real-cosmology training workflow:**

```bash
# Single-GPU: load the snapshot, subsample, train HMMP, report MSE / power spectrum.
python scripts/train_real.py --snapshot data_cache/snapshot_014.hdf5 \
  --max-particles 4000 --epochs 40 --grid-n 48

# Multi-GPU (torchrun), node-sharded, full interaction list.
torchrun --nproc_per_node=4 scripts/train_real_dist.py \
  --snapshot data_cache/snapshot_014.hdf5 --max-particles 2300000 \
  --grid-n 256 --k 12 --hidden 128 --layers 3 --epochs 50
```

See [`scripts/train_real.py`](scripts/train_real.py) and
[`scripts/train_real_dist.py`](scripts/train_real_dist.py) for full CLI options.

---

## Installation

```bash
# CPU (fast tests / smoke)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# GPU training with CAMELS real-data support (2x / 4x A800)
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

# 2. Train HMMP on the synthetic field (a few epochs)
python scripts/train.py --config configs/train_small.yaml

# 3. Reproduce the paper figures from real measured numbers
python scripts/make_figures.py --results outputs/results
```

---

## Repository layout

```
laniakea_hmmp/
├── data/        # synthetic generator + public data adapters + graph construction
├── models/      # barnes_hut (octree+multipole), gravity (message fn), hmmp (model), baselines, losses
├── evaluate/    # power spectrum, topological distance, permutation significance
├── train/       # trainer, evaluator, CLI
├── viz/         # paper-figure plotting
scripts/         # entry-points: generate_data, train, evaluate, scaling, make_figures
configs/         # yaml configs for small / mid / full-scale runs
tests/           # unit + smoke tests (CPU-friendly)
docs/            # proof notes + reproducibility guide
```

---

## Reproducing the paper

See [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) for a step-by-step, scale-by-scale protocol, including how each figure and each reported number is produced and what hardware it needs.

For the theory, see [`docs/DERIVATION.md`](docs/DERIVATION.md): the closure argument for the
kernel-space error bound, its explicit assumptions (Lipschitz message + contractive
aggregation + truncated multipole kernel), how it differs from the classical Barnes–Hut
force bound, and the scope of the "to our knowledge, first" claim.

**Pinned code version.** Every number reported in the paper was produced from the state
tagged **`v1.0-paper`**:

```bash
git checkout v1.0-paper     # exact code that produced the reported numbers
pytest tests/ -q            # 41 tests, all passing at this tag
```

Use that tag (not `main`) if you are trying to reproduce a specific number, since later
commits may add analyses on top.

---

## Citation

```bibtex
@misc{laniakea_hmmp,
  title  = {Hierarchical Multipole Message Passing on Cosmic Graphs for Scalable Universe-Scale Structure Reconstruction},
  author = {Laniakea-HMMP contributors},
  year   = {2025},
}
```

---

## References

Only verifiable, directly relevant references are listed; entries from earlier drafts that
could not be confirmed have been removed.

- Barnes, J. & Hut, P. (1986). A hierarchical O(N log N) force-calculation algorithm.
  *Nature*, 324, 446–449.
- Battaglia, P. et al. (2016). Interaction networks for learning about objects,
  relations and physics. *NeurIPS*.
- Bronstein, M. et al. (2021). Geometric deep learning: grids, groups, graphs, geodesics,
  and gauges. *arXiv:2104.13478*.
- Greengard, L. & Rokhlin, V. (1987). A fast algorithm for particle simulations.
  *Journal of Computational Physics*, 73, 325–348.
- Greydanus, S. et al. (2019). Hamiltonian neural networks. *NeurIPS*.
- Hamilton, W. et al. (2017). Inductive representation learning on large graphs. *NeurIPS*.
- He, S. et al. (2019). Learning to predict the cosmological structure formation. *PNAS*,
  116(28), 13825–13832.
- Kipf, T. & Welling, M. (2017). Semi-supervised classification with graph convolutional
  networks. *ICLR*.
- Lanusse, F. et al. (2021). Deep generative models for cosmological simulations.
  *NeurIPS* (workshop).
- Lu, L. et al. (2021). Fourier neural operator for parametric partial differential
  equations. *ICLR*.
- Pfaff, T. et al. (2021). Learning mesh-based simulation with graph networks. *ICLR*.
- Raissi, M. et al. (2019). Physics-informed neural networks. *Journal of Computational
  Physics*, 378, 686–707.
- Sanchez-Gonzalez, A. et al. (2020). Learning to simulate complex physics with graph
  networks. *ICML*.
- Satorras, V. et al. (2021). E(n) equivariant graph neural networks. *ICML*.
- Springel, V. (2005). The cosmological simulation code GADGET-2. *MNRAS*, 364, 1105–1134.
- Vaswani, A. et al. (2017). Attention is all you need. *NeurIPS*.
- Veličković, P. et al. (2018). Graph attention networks. *ICLR*.
- Villaescusa-Navarro, F. et al. (2023). The CAMELS project: public data release.
  *ApJS*, 265, 54 (arXiv:2201.01300).
- Wu, Z. et al. (2021). A comprehensive survey on graph neural networks. *IEEE TNNLS*.

---

## License

Apache-2.0. See [`LICENSE`](LICENSE).
