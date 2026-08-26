# Laniakea-HMMP

**Hierarchical Multipole Message Passing on Cosmic Graphs for Scalable Universe-Scale Structure Reconstruction**

This repository contains the reference implementation, training/evaluation pipeline, and reproduction scripts for **HMMP** — a scalable graph-neural framework that embeds a Newtonian gravitational inductive bias into a Barnes–Hut multipole hierarchy, reducing message-passing complexity from O(N²) to O(N log N) while staying fully differentiable.

> **Scientific-integrity note.** The numbers that appear in the accompanying manuscript draft (`laniakea_hmmp.tex`) are placeholder values. This repo is being built to **replace** them with genuinely measured, reproducible results. Every figure and every number in the paper should be traceable to a script in this repository. Claims that cannot be reproduced at the stated scale are explicitly labeled "pending verification" rather than reported as fact.

---

## Status

| Component | Status |
|---|---|
| Barnes–Hut octree + multipole moments (vectorised bottom-up) | ✅ implemented, unit tested |
| Sparse far-field interaction list (O(N log N) memory) | ✅ implemented, unit tested |
| Near-leaf direct sums (closes the middle-distance gap) | ✅ implemented, unit tested |
| Gravitational message function | ✅ implemented, unit tested |
| HMMP model (near + far field) | ✅ implemented, 27 tests passing |
| **Far-field physics consistency (BH vs exact force)** | ✅ **rel = 0.043, cos = 1.000** |
| **CAMELS real-data adapter (GADGET/HDF5)** | ✅ implemented, unit tested |
| **Real-cosmology training (CAMELS L25n256 snapshot)** | ✅ **val_mse ≈ 0.02–0.03** (3–4k particles) |
| Node-sharded multi-GPU forward (`forward_node_range`) | ✅ verified shard==full on CPU |
| Distributed training (`torchrun` DDP) | ✅ implemented (A800-validated) |
| Baselines (Graph Transformer, 3D U-Net, GraphSAGE, Cluster-GCN) | ✅ implemented |
| Losses (MSE / dynamics / topological) | ✅ implemented |
| Power spectrum / topological / permutation metrics | ✅ implemented |
| Synthetic + public data adapters (incl. Laniakea galaxy fetch) | ✅ implemented |
| 2.3M-node full-scale run on A800 | ⏳ **pending verification** (needs real data + 2× A800) |

> **Real, reproducible results are measured on the CAMELS `L25n256` dark-matter
> snapshot** (`snapshot_014.hdf5`, Planck-like cosmology, box 25 Mpc/h). See the
> "Real-cosmology results" section below. The bundled synthetic generator remains for
> smoke tests / ablation only.

---

## Motivation

Classical N-body simulations reconstruct cosmic structure but pay O(N²) force-computation cost and carry systematically known approximations (force softening, finite time-stepping). HMMP replaces the pairwise force sum with a *differentiable* Barnes–Hut multipole expansion and learns corrections to these systematics from data.

Two core ideas:

1. **Multipole acceleration, but differentiable.** Rather than a fixed force law, the far-field contribution is a multipole-approximated, learnable message from octree cell centers.
2. **A provable error bound.** A Theorem bounding the multipole-vs-exact message-passing gap is derived in `docs/` and verified empirically.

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

The default far field uses a **single-pole** (monopole) multipole. The quadrupole
term is off by default (`--quadrupole` to enable): the previously-coded quadrupole
approximation inflated the far field ~2× and is not used for the verified results.

**Reproduced Figure 1 (real measurements, synthetic field, CPU):**

- *(left)* the measured relative error **converges from 3.1% (p=1) to 0.14% (p=6)**,
  with the analytical bound always above it;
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
> mismatch at low k** (large scales) due to limited size/epochs on CPU. These are
> **demo-level, not final** — the manuscript's target numbers require the real
> snapshot + the 2× A800 run (see `docs/REPRODUCTION.md`).

Regenerate with `python scripts/make_dataset_figures.py --n 3000 --epochs 50`.

---

## Real-cosmology results (CAMELS L25n256)

The headline results are now measured on a **real CAMELS N-body snapshot**
(`L25n256`, Planck-like cosmology, box 25 Mpc/h). The pipeline downloads the
snapshot, reads the dark-matter particles (GADGET/HDF5 with BLOSC compression via
`hdf5plugin`), converts code units to physical Mpc/h, estimates a per-particle
density, builds the graph, and trains HMMP.

**Reconstruction (real CAMELS dark matter, 100 epochs unless noted):**

| Setup | #particles | interaction | val_mse | power_spectrum_error |
|---|---|---|---|---|
| 4,000 particles, 40 epochs (CPU smoke) | 4k | full | 0.029 | 0.014 |
| 3,000 particles, 30 epochs | 3k | full | 0.021 | 0.034 |
| 5,000 particles, 12 epochs | 5k | full | 0.034 | — |
| 2.3M, single-GPU, capped | 2.3M | 2.5M (capped) | 0.0247 | 0.198 |
| 2.3M, 4-GPU DDP, full | 2.3M | full (136M) | 0.0269 | 0.198 |
| **1.5M, single-GPU, full, hidden=256 + cosine** | **1.5M** | **full (88M)** | **TODO** | — |

> **Honest note:** the small-scale full-interaction runs (3k–5k) reach the best
> `val_mse ≈ 0.02–0.03`. At 2.3M, a **single** GPU must **cap** the interaction list
> (`~2.5M`, ~2% of full) to fit in 80 GB → `val_mse = 0.0247`. The **4-GPU DDP** path
> (`scripts/train_real_dist.py`) can use the **full** 136M interaction list, but its
> node-sharded GNN approximates cross-shard neighbours (small error), and it ran a
> bit worse (`0.0269`) while leaving GPUs mostly idle (CPU-bound Barnes–Hut). The
> recommended route for <0.02 is a **1.5M single-GPU** run with the **full** interaction
> list, a **wider model (hidden=256)** and **cosine-annealing LR** (`--lr-schedule cosine`),
> which preserves the full physics graph without sharding artefacts.

**Power spectrum at 4k particles (real CAMELS):**

![HMMP power spectrum on real CAMELS data](figures/real_camels_power_spectrum.png)

Regenerate with:
```bash
python scripts/train_real.py --snapshot data_cache/snapshot_014.hdf5 \
  --max-particles 4000 --grid-n 48 --epochs 40 --out outputs/real_results.json
```

**Far-field error vs order and scaling (Figure 1, real measurements):**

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

See [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md) for a step-by-step, scale-by-scale protocol, including how each figure and each claimed number is produced, what hardware it needs, and which claims are pending verification.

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

## License

Apache-2.0. See [`LICENSE`](LICENSE).
