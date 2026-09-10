# Reproducibility Guide

This document explains *exactly* how each number and figure in the manuscript is
produced, what hardware each step needs, and which claims are still **pending
verification**. The guiding rule: **any number in the paper must be traceable to a
script in this repo** and regenerable by running the documented command.

---

## 1. The honest position

Earlier drafts of this work contained claims that could not be reproduced from this
repository (a DESI observational analysis, weak-lensing filament detection, a 3.2σ Laniakea
flow candidate, and a bottleneck-distance `d_B = 0.0047`). **Those claims have been removed,
not restated.** What follows reports only results measured here.

| Claim in the current paper | Reproducible? | How | Hardware |
|---|---|---|---|
| HMMP reduces message passing to O(N log N) | ✅ measured | `scripts/scaling.py` | any |
| The multipole error bound orders the observed error | ✅ measured | `scripts/scaling.py` (error-vs-order) | any |
| Physical force matches exact N-body (rel 0.019, cos 0.9998) | ✅ measured | `scripts/exact_nbody.py` | 1 GPU |
| Reconstruction MSE 0.022613 ± 0.000343 (3 seeds) | ✅ measured | `scripts/train_real_dist.py` | 4×A800 |
| Peak-memory scaling (0.16 → 1.06 GB, 10K → 200K) | ✅ measured | `scripts/benchmark_memory.py` | 1 GPU |
| Baseline ranking (HMMP / Graph Transformer / Cluster-GCN) | ✅ measured | `scripts/benchmark_baselines.py` | 1 GPU |
| GraphSAGE / 3D U-Net not competitive | ⚠️ **not tuned** | same script, shared budget | 1 GPU |
| Cross-simulator zero-shot (Astrid) | ❌ negative | `scripts/cross_scale_test.py` (domain-adapted 1.94 only) | 1 GPU |

> **Negative results are kept, not hidden.** The cross-simulator zero-shot transfer did not
> work and is reported as such; the GraphSAGE / 3D U-Net numbers are flagged as
> not-converged rather than presented as tuned competitors.

---

## 2. Installation

```bash
python -m venv .venv && source .venv/bin/activate   # Linux
# .venv\Scripts\activate                             # Windows

# CPU (fast smoke / tests)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

# GPU (2x A800) with topology
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -e ".[all]"
```

---

## 3. Step-by-step protocol

### Step 0 — sanity check the package installs

```bash
python -c "import laniakea_hmmp; print(laniakea_hmmp.__version__)"
```

### Step 1 — run the test suite (CPU, fast)

```bash
pytest tests/ -q
```

This covers the Barnes–Hut tree/multipole moments, the sparse far-field
interaction list (sparsity, opening criterion, no self-leaf), the **far-field
physics consistency** (`tests/test_farfield_physics.py`: BH near-leaf + far vs
exact force, `rel < 0.2` and `cos > 0.99`), and the CIC power-spectrum
estimator. **23 tests.**

### Step 2 — generate a small cosmic field + graph

```bash
python scripts/generate_data.py --n 5000 --out outputs/synthetic/n5000
```

Writes particle arrays and reports the graph edge count. No data download needed.

### Step 3 — verify the far field is physically consistent

The most important correctness check (single-pole Barnes–Hut, standard sign):

```bash
pytest tests/test_farfield_physics.py -v
```

It asserts that **BH (near-leaf + far) matches the exact pairwise force** with
relative error < 0.2 and direction agreement cos > 0.99. On the bundled synthetic
field at N=800 this is measured at **rel = 0.043, cos = 1.000**.

### Step 4 — scaling and error-vs-order (Figure 1)

```bash
python scripts/scaling.py --out outputs/scaling.json
python scripts/make_figures.py --scaling outputs/scaling.json
```

Writes `hmmp_time` (per-forward time vs. N) and the relative error vs multipole
order `p` (measured on the **full BH force**). Figure 1 (left: error converging
3.1%→0.14%; right: O(N log N) vs intractable O(N²)) is generated from this.

### Step 5 — train on the real CAMELS snapshot (the main result)

Single GPU (pure multipole update):

```bash
python scripts/train_real.py --npz data_cache/camels_2M3.npz \
  --epochs 200 --grid-n 256 --hidden 128 --layers 3 \
  --edge-chunk 250000 --use-checkpoint --max-interactions 2500000 \
  --seed 0 --out outputs/main_seed0.json
```

Distributed, physics-injected variant (the headline 0.022613; 4 x A800):

```bash
torchrun --nproc_per_node=4 --standalone scripts/train_real_dist.py \
  --npz data_cache/camels_2M3.npz --grid-n 256 --k 12 \
  --hidden 128 --layers 3 --epochs 200 --lr 1e-3 \
  --max-interactions None --edge-chunk 250000 --use-checkpoint \
  --use-transformer --transformer-layers 1 --seed 0 \
  --plot-path figures/vis_slice_2M3.png \
  --out outputs/dist_phys_pk.json
```

`--loss-type weighted` switches the density loss to the high-density-weighted variant used
to counter over-smoothing. `--seed` repeats a run for the three-seed error bars.

### Step 6 — baselines (shared protocol, no per-baseline search)

**100K scale** (Table 3 in the paper; one run per method):

```bash
python scripts/benchmark_baselines.py --npz data_cache/camels_2M3.npz \
  --n 100000 --epochs 100 --hidden 128 --layers 3 --grid-n 256 \
  --models hmmp,graph_transformer,uvnet3d,graphsage,clustergcn \
  --seed 0 --out outputs/baseline_100k_new.json
```

**500K scale, three seeds** (Table 4). This must be run at the *same* epoch budget as the
100K table (100 epochs) and with seeds, otherwise the val/test metrics disagree simply
because the models are under-trained:

```bash
for seed in 0 1 2; do
  python scripts/benchmark_baselines.py --npz data_cache/camels_2M3.npz \
    --n 500000 --epochs 100 --hidden 128 --layers 3 --grid-n 256 \
    --seed $seed \
    --models hmmp,graph_transformer,clustergcn,graphsage \
    --out outputs/baseline_500k_100ep_seed${seed}.json
done
```

> **A note on the earlier 500K artifact.** `outputs/baseline_500k.json` is a **30-epoch**
> run. At that budget nothing has converged and the val and test metrics disagree (HMMP is
> best on val, worst on test), which is why the paper reports the 100-epoch three-seed
> numbers above and quotes both metrics explicitly. Do not compare a 30-epoch artifact
> against the 100-epoch table.

Aggregate the three seeds into the mean/std quoted in Table 4:

```bash
python - <<'EOF'
import json, glob, statistics as st
rows = {}
for f in sorted(glob.glob("outputs/baseline_500k_100ep_seed*.json")):
    for r in json.load(open(f))["results"]:
        rows.setdefault(r["model"], []).append((r["best_val_mse"], r["test_mse"]))
for m, v in rows.items():
    for i, name in enumerate(("val", "test")):
        xs = [x[i] for x in v]
        print(f"{m:18s} {name}: {st.mean(xs):.4f} +/- {st.stdev(xs):.4f}  (n={len(xs)})")
EOF
```

All baselines share the same graph, split, target and optimisation budget (AdamW, lr
1e-3, wd 1e-4, clip 1.0, no scheduler, no early stopping). There is **no
per-baseline hyper-parameter search**; GraphSAGE and 3D U-Net are reported as
not-converged / not-tuned and are excluded from the head-to-head ranking (see the appendix
"Baseline tuning protocol" in `paper.tex`).

### Step 7 — memory scaling and the exact N-body reference

```bash
python scripts/benchmark_memory.py --npz data_cache/camels_2M3.npz \
  --scales 10000,50000,100000,200000 \
  --models hmmp,graph_transformer,graphsage,clustergcn \
  --out outputs/memory_compare.json

python scripts/exact_nbody.py --npz data_cache/camels_2M3.npz \
  --n 2000 --softening 1e-4 --out outputs/exact_nbody.json
```

---

## 4. Scale ladder and hardware mapping

| N (nodes) | Config | Hardware | Expected wall time |
|---|---|---|---|
| 3k | `scripts/make_dataset_figures.py --n 3000` | any CPU | ~1 min |
| 5k | `train_small.yaml` | any CPU | ~1-2 min |
| 50k | `train_mid.yaml` | 1 GPU | ~10-20 min |
| 500k | custom | 1x A800 | ~hours |
| 2.3M | `train_full.yaml` | 2x A800 | ~days (pending data) |

> **Far-field memory.** The HMMP far field uses a sparse interaction list, not a
> dense `(N,K)` matrix. On a 30k-node graph it keeps **1.26%** of the dense
> interaction entries and runs the far field **~70× faster**. This is what makes
> 2.3M nodes feasible instead of OOMing (see `scripts/benchmark_farfield.py`).

---

## 5. Getting real N-body data

The paper uses the public **CAMELS IllustrisTNG `L25n256`** snapshot
(`CV_14/snapshot_014`, z ≈ 6, box 25 Mpc/h). Download it with:

```bash
python scripts/download_camels.py            # see the URL/TOTAL constants at the top
```

then extract the particle contract (positions, masses, velocities, target density):

```bash
python scripts/extract_2m3.py --snapshot data_cache/snapshot_014.hdf5 \
  --max-particles 2300000 --out data_cache/camels_2M3.npz
```

`src/laniakea_hmmp/data/camels.py` holds the reader (`load_gadget_particles`) and the
`CamelsSnapshotAdapter`; `--box-phys` is available for cross-box boxes. The bundled
synthetic generator remains for CPU smoke tests only.

---

## 6. Making a claim is a checkpoint, not an assumption

Before putting a number in the paper:

- [ ] The number is the **output of a script** in this repo (not hand-written).
- [ ] The config/dataset that produced it is committed or documented.
- [ ] The hardware/time is recorded so a reviewer can reproduce it.
- [ ] If a number could not be produced, it is **removed** or explicitly labelled
      *not measured / not tuned* — never silently asserted.

Use `docs/PAPER_CLAIMS.md` to log each claim and its provenance.
