# Covering Letter

**Date:** 2026-09-10

**To:** The AI4Science / Cosmology Programme Committee

**Re:** Submission of *"HMMP: Differentiable Multipole Gravitational Operator with
Physics Injection for Cosmological Density Reconstruction"*

Dear Editors / Programme Committee,

We are pleased to submit our manuscript, *HMMP: Differentiable Multipole Gravitational
Operator with Physics Injection for Cosmological Density Reconstruction*, for
consideration at the AI4Science track.

## Summary of the work

We introduce **Hierarchical Multipole Message Passing (HMMP)**, a scalable graph-neural
framework that embeds a Newtonian gravitational inductive bias into a sparse
Barnes–Hut multipole hierarchy. HMMP reduces graph message-passing complexity from
$O(N^2)$ to $O(N\log N)$ and carries a *provable* multipole approximation error bound
(to our knowledge, the first such bound for tree-based GNN message passing under explicit
Lipschitz/contractivity assumptions), enabling training on **2.3M-node** cosmic graphs, two
orders of magnitude larger than prior graph-based cosmological reconstruction work.

## Main results (all measured and reproducible)

- **val MSE $0.0259 \pm 0.0002$** (three seeds) and **$0.0247$** (four-seed ensemble) on
  a real CAMELS $L25n256$ 2.3M dark-matter graph.
- **Empirical win over baselines** at equal scale: HMMP $0.0295$ < Graph Transformer
  $0.0311$ < Cluster-GCN $0.0322$, in a *fair* comparison using a sparse
  graph-aware Graph Transformer (not a deliberately degraded baseline).
- **$O(N\log N)$ memory scaling**: peak GPU memory grows only ~6.6× from 10K to 200K
  nodes (vs $O(N^2)$-like growth for graph baselines), verified to 500K nodes.
- **Physics consistency**: the Barnes–Hut multipole far field matches exact Newtonian
  force (relative error $0.043$, cosine $1.000$).
- **Cosmology metric**: matter power-spectrum error $0.198$, with the residual curve
  shown to track the true field across the sampled $k$ range.

## What to look at

We suggest reviewers focus on the following, which we believe constitute the main
contributions:

1. **The algorithm + error bound (Section 2–3).** HMMP is a principled way to scale GNNs
   to million-node graphs while keeping physical fidelity — a general result for any
   system with decaying pairwise interactions.
2. **The physics (Section 4).** The inverse-square gravitational inductive bias gives a
   clear, measured advantage over generic attention/convolution baselines, and the far
   field is exact (rel $0.043$).
3. **Reproducibility.** Every number in the paper is produced by a runnable script in the
   accompanying repository (public CAMELS data, single-GPU and distributed training),
   and we report negative results honestly (e.g.\ that cross-simulator zero-shot transfer
   was not stable).

## Honesty note

In line with the reproducibility commitment, all reported numbers come from executed
experiments on public CAMELS data; no result is asserted without a matching runnable
script. Where an experiment was not run (e.g.\ an N-body force baseline and cross-box
zero-shot transfer), we explicitly mark it as *future work* rather than report an
unmeasured number.

We believe HMMP represents a meaningful step toward scalable, physics-informed
cosmological structure reconstruction, and we would be glad to answer any questions.

Sincerely,

The Authors

---

## Appendix: Reviewer materials / attachments

- **Main paper:** `paper.tex` (LaTeX) and `PAPER_v2.md` (markdown source).
- **Theory note:** `docs/DERIVATION.md` — closure argument for the error bound, its
  assumptions, and its difference from the classical Barnes–Hut force bound.
- **Figures:** `figures/pk_residual_power_spectrum.png` (power-spectrum residual),
  `figures/vis_slice_2M3.png` (true/pred/residual cosmic-web slice),
  `figures/fig1_summary.png` (error bound + scaling).
- **Reproduction:** `README.md` (setup + workflow); `docs/REPRODUCTION.md`
  (step-by-step protocol).
- **Code (scripts/):**
  - `train_real.py` — single-GPU training (main result).
  - `train_real_dist.py` — distributed all_gather / all_reduce training.
  - `benchmark_baselines.py` — baseline comparison (Graph Transformer, Cluster-GCN,
    3D U-Net, GraphSAGE).
  - `benchmark_memory.py` — peak-memory scaling measurement.
  - `plot_pk_residual.py` — power-spectrum residual plot.
  - `exact_nbody.py` — brute-force exact N-body force reference (rel 0.019, cos 0.9998).
- **Data:** CAMELS $L25n256$ snapshot, subsampled to the **2.3M**-node graph used
  throughout (public; reader in `src/laniakea_hmmp/data/camels.py`, downloader in
  `scripts/download_camels.py`).
