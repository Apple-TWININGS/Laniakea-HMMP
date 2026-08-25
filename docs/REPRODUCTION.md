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
| HMMP reconstructs density (small scale) | ✅ yes | `scripts/train.py` | CPU (n=5k) / any GPU |
| HMMP surpasses N-body at 1/1000th cost | ⚠️ **pending verification** | needs real N-body reference + 2.3M run | 2x A800 |
| 3.2σ Laniakea flow candidate | ⚠️ **pending verification** | needs real survey data | 2x A800 + data |
| Topological fidelity d_B=0.0047, p<0.001 | ⚠️ scale-dependent | `scripts/train.py` + gudhi | GPU + gudhi |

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

### Step 1 — generate a small cosmic field + graph

```bash
python scripts/generate_data.py --n 5000 --out outputs/synthetic/n5000
```

This writes particle arrays and reports the graph edge count. No data download needed.

### Step 2 — smoke-train HMMP on CPU

```bash
python scripts/train.py --config configs/train_small.yaml --out outputs/results_small.json
```

Produces a training/validation curve and a final `val_mse`. This is a real number —
it is the MSE of HMMP on held-out nodes of a synthetic cosmic field at `n=5000`.

### Step 3 — scaling and error-vs-order

```bash
python scripts/scaling.py --out outputs/scaling.json
```

Writes `hmmp_time` (per-forward time vs. N) and `rel_err` vs. multipole order `p`.
Figure 1 (left + right) is generated from this.

### Step 4 — regenerate the paper figures

```bash
python scripts/make_figures.py --scaling outputs/scaling.json --results outputs/results_small.json
```

### Step 5 — larger runs on 2x A800

Move to `configs/train_mid.yaml`, then scale up. **Before any scientific claim**,
swap the synthetic adapter for the real-snapshot adapter (`data/adapters.py`
`NumpySnapshotAdapter` + `convert_snapshot_to_contract`) so the numbers reflect real
cosmology rather than a synthetic field.

---

## 4. Scale ladder and hardware mapping

| N (nodes) | Config | Hardware | Expected wall time |
|---|---|---|---|
| 5k | `train_small.yaml` | any CPU | ~1 min |
| 50k | `train_mid.yaml` | 1 GPU | ~10-20 min |
| 500k | custom | 1x A800 | ~hours |
| 2.3M | `train_full.yaml` | 2x A800 | ~days (pending data) |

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
