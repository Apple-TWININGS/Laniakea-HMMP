# Laniakea-HMMP

**Hierarchical Multipole Message Passing on Cosmic Graphs for Scalable Universe-Scale Structure Reconstruction**

This repository contains the reference implementation, training/evaluation pipeline, and reproduction scripts for **HMMP** — a scalable graph-neural framework that embeds a Newtonian gravitational inductive bias into a Barnes–Hut multipole hierarchy, reducing message-passing complexity from O(N²) to O(N log N) while staying fully differentiable.

> **Scientific-integrity note.** The numbers that appear in the accompanying manuscript draft (`laniakea_hmmp.tex`) are placeholder values. This repo is being built to **replace** them with genuinely measured, reproducible results. Every figure and every number in the paper should be traceable to a script in this repository. Claims that cannot be reproduced at the stated scale are explicitly labeled "pending verification" rather than reported as fact.

---

## Status

| Component | Status |
|---|---|
| Barnes–Hut octree + multipole moments | ✅ implemented, unit tested |
| Gravitational message function | ✅ implemented, unit tested |
| HMMP model (near + far field) | ✅ implemented, smoke tested (CPU) |
| Losses (MSE / dynamics / topological) | ✅ implemented |
| Baselines (Graph Transformer, 3D U-Net, GraphSAGE, Cluster-GCN) | ✅ implemented |
| Power spectrum / topological / permutation metrics | ✅ implemented |
| Synthetic + public data adapters | ✅ implemented |
| Training / evaluation / scaling CLI | ✅ implemented |
| Paper figure generation (Fig 1/2/3) | ✅ scripts provided |
| 2.3M-node full-scale run on A800 | ⏳ **pending verification** (needs real data + 2× A800) |

---

## Motivation

Classical N-body simulations reconstruct cosmic structure but pay O(N²) force-computation cost and carry systematically known approximations (force softening, finite time-stepping). HMMP replaces the pairwise force sum with a *differentiable* Barnes–Hut multipole expansion and learns corrections to these systematics from data.

Two core ideas:

1. **Mulitpole acceleration, but differentiable.** Rather than a fixed force law, the far-field contribution is a learned, multipole-approximated message from octree cell centers.
2. **A provable error bound.** Theorem (bounding the multipole-vs-exact message-passing gap) is derived in `docs/` and verified empirically.

---

## Installation

```bash
# CPU (fast tests / smoke)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# GPU training with topology support (2x A800)
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[all]"
```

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
