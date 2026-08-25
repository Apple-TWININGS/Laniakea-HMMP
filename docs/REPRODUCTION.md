# Reproducibility Guide

This document explains *exactly* how each number and figure in the manuscript is
produced, what hardware each step needs, and which claims are still **pending
verification**. The guiding rule: **any number in the paper must be traceable to a
script in this repo** and regenerable by running the documented command.

---

## 1. The honest position

The manuscript draft (`laniakea_hmmp.tex`) currently contains *placeholder* values
for the results (MSE, sigma, d_B, cost figures). This repository is the engine that
replaces those placeholders with real, measured, reproducible results.

When a claim **cannot** be reproduced at the scale stated in the paper (because the
full Dark Sky dataset and 2x A800 are not yet in hand), it must be reported as
**pending verification**, not as fact. The table below tracks that for every
headline claim.

| Manuscript claim | Reproducible today? | How | Hardware |
|---|---|---|---|
| HMMP reduces complexity to O(N log N) | ✅ yes | `scripts/scaling.py` | CPU fine |
| Multipole approximation error bound is tight | ✅ yes | `scripts/scaling.py` | CPU fine |
| **Far field is physically consistent (BH ≈ exact force)** | ✅ yes | `tests/test_farfield_physics.py` | CPU fine |
| HMMP reconstructs density (small scale) | ✅ yes | `scripts/make_dataset_figures.py` | CPU (n=3k) / any GPU |
| Power spectrum / topology figures | ✅ yes (demo-level) | `scripts/make_dataset_figures.py` | CPU |
| HMMP surpasses N-body at 1/1000th cost | ⚠️ **pending verification** | needs real N-body reference + 2.3M run | 2x A800 |
| 3.2σ Laniakea flow candidate | ⚠️ **pending verification** | needs real survey data | 2x A800 + data |
| Topological fidelity d_B=0.0047, p<0.001 | ⚠️ scale-dependent | `scripts/train.py` + gudhi | GPU + gudhi |

> **Focus of this repo right now:** the **method correctness and scalability** of the
> HMMP far field are verified and reproduced on the bundled synthetic field. The
> **cosmological claims** (surpassing N-body, Laniakea flow, d_B) are still pending
> the real snapshot + 2× A800 run.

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

### Step 5 — train a small model and emit Figure 2/3

```bash
python scripts/make_dataset_figures.py --n 3000 --epochs 50
```

Trains HMMP on the synthetic field and writes Figure 2 (power spectrum) and
Figure 3 (topology). On N=3000/50 epochs this yields a converged `val_mse ~= 0.05`
and a power spectrum that broadly matches the target. **These are demo-level** —
see the caveat in the README; the final numbers need the real snapshot + A800.

### Step 6 — full-scale run on 2x A800

Move to `configs/train_mid.yaml`, then scale up. **Before any scientific claim**,
swap the synthetic adapter for the real-snapshot adapter (`data/adapters.py`
`NumpySnapshotAdapter` + `convert_snapshot_to_contract`) so the numbers reflect real
cosmology rather than a synthetic field.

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

The default pipeline uses the bundled synthetic generator. To use real snapshots:

1. Convert a snapshot (Dark Sky, or a smaller public simulation) to the contract
   format:

   ```python
   from laniakea_hmmp.data.adapters import convert_snapshot_to_contract
   convert_snapshot_to_contract(pos, mass, velocity, out_path="dark_sky.npz")
   ```

2. Point the CLI at it (add a `--adapter numpy --snapshot dark_sky.npz` path, or load
   it in a small script). This makes the full-scale numbers scientifically meaningful.

---

## 6. Making a claim is a checkpoint, not an assumption

Before putting a number in the paper:

- [ ] The number is the **output of a script** in this repo (not hand-written).
- [ ] The config/dataset that produced it is committed or documented.
- [ ] The hardware/time is recorded so a reviewer can reproduce it.
- [ ] Any claim that can't run at stated scale is labelled **pending verification**.

Use `docs/PAPER_CLAIMS.md` to log each claim and its provenance.
