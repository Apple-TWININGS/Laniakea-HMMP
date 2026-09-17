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
| Forward-pass time: 47.792956× over N=1000→20000 on one A800 (26.68× on CPU) — no complexity class quoted, because the benchmark clouds are not self-similar | ✅ measured (post-D8) | `scripts/scaling.py` | 1 GPU |
| Opening-angle dependence is observed (0.0032450 … 0.00018170) | ✅ measured (post-D8) | `scripts/scaling.py` | 1 GPU |
| Multipole-order dependence: ratio×θ = 1.171843 ± 0.064655 over 21 settings (5.5174%) | ✅ measured | `scripts/sweep_multipole_order.py` | 1 GPU |
| Complete operator matches exact N-body: rel 0.019235, cos 0.999815 (N=2000, θ=0.5) | ✅ measured | `scripts/exact_nbody.py` | 1 GPU |
| The centre-of-mass opening criterion fails at θ=0.70 (up to 1.5e3 at p=0, 5.1e8 at p=1) | ✅ measured | `scripts/sweep_multipole_order.py` | 1 GPU |
| Peak memory 199.12 MB → 11351.59 MB (10K → 2.3M, capped at 2.5M); uncapped 2.3M needs 71416.82 MB and `expandable_segments:True` | ✅ measured (post-D8) | `scripts/benchmark_memory.py` | 1 GPU |
| Sparse interaction list is 1.26% of the dense N·K matrix (2,590,043 vs 206,280,000) | ✅ measured | `scripts/benchmark_farfield.py` | any |
| Density-reconstruction MSE, baseline ranking, P(k) | ❌ **withdrawn** | target leak in the node features — see `PROVENANCE.md` §3.0 and Appendix D1 of the paper | — |
| Cross-simulator zero-shot (Astrid) | ❌ negative | `scripts/cross_scale_test.py` | 1 GPU |

> **Negative results and withdrawn results are kept, not hidden.** The cross-simulator zero-shot
> transfer did not work and is reported as such. Separately, an earlier version of this work
> compared reconstruction MSE against graph baselines; **that entire comparison was withdrawn**
> after the node features were found to leak the regression target (`x[:, 0]` was bit-identical to
> the label, and `x[:, 1]` was a global constant). No claim in the current paper depends on it.
> The full account is in `PROVENANCE.md` §3.0.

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

Writes `hmmp_time` (per-forward time vs. N) and the relative force error along an
**opening-angle** sweep (measured on the **full BH force**: near-leaf direct sums plus the
far-field multipole).

> **What the error-vs-order sweep actually varies.** `measure_error_vs_order` maps its index
> `s = 1..6` to the opening angle via `theta = max(0.05, 0.7 / (1 + 0.5*s))` and holds the
> multipole truncation fixed at **monopole only** (`HMMP(..., use_quadrupole=False)`). The
> comparison curve it stores is the geometric factor `(R/r)^(s+1)` at the measured mean
> opening ratio — a scaling proxy, not Proposition 3.1 evaluated with realised constants. So
> this experiment measures the **dependence on the opening angle**, *not* the dependence on the
> multipole order. Any text describing the axis as "multipole order `p`" is wrong.
>
> **That gap is now closed separately.** The true order dependence is measured by
> `scripts/sweep_multipole_order.py`, which runs `use_quadrupole=False` against `True`
> (p=0 vs p=1) over a grid of N and theta:
>
> ```bash
> python scripts/sweep_multipole_order.py \
>   --n-list 2000 8000 32000 --theta-list 0.15 0.2 0.25 0.3 0.4 0.5 0.6 0.7 \
>   --out outputs/multipole_order_sweep.json
> ```
>
> Result: the ratio of complete-operator force errors (p=0 over p=1), multiplied by theta, is
> **1.171843 ± 0.064655** (relative scatter 5.5174%) over the 21 settings with
> theta in [0.15, 0.60] — i.e. the ratio is proportional to `1/theta`, exactly the `R/r`
> factor that the `(R/r)^(p+2)` scaling predicts. Above theta = 0.7 the centre-of-mass opening
> criterion admits cells overlapping the query particle and the expansion breaks down
> entirely. See Section 4.3 and the Limitations section of `paper.tex`.

Figure 1 (left: force error falling 0.32% → 0.018% as the opening tightens, post-D8; right:
sub-quadratic growth vs intractable O(N²) — not labelled O(N log N), see the scaling caveat above)
is generated from this.

### Step 5 — train on the real CAMELS snapshot (the main result)

Single GPU (pure multipole update):

```bash
python scripts/train_real.py --npz data_cache/camels_2M3.npz \
  --epochs 200 --grid-n 256 --hidden 128 --layers 3 \
  --edge-chunk 250000 --use-checkpoint --max-interactions 2500000 \
  --seed 0 --out outputs/main_seed0.json
```

Distributed, physics-injected variant (4 x A800). Run **5 seeds** and archive the weights:

```bash
for seed in 0 1 2 3 4; do
  torchrun --nproc_per_node=4 --standalone scripts/train_real_dist.py \
    --npz data_cache/camels_2M3.npz --grid-n 256 --k 12 \
    --hidden 128 --layers 3 --epochs 200 --lr 1e-3 \
    --max-interactions None --edge-chunk 250000 --use-checkpoint \
    --use-transformer --transformer-layers 1 --seed $seed \
    --save-model outputs/phys_seed${seed}.pt \
    --out outputs/dist_phys_pk_seed${seed}.json
done
```

`--save-model` archives weights + config so any metric (P(k), correlation coefficients,
halo/void statistics) can be **recomputed without retraining** — this is what makes the
reported numbers re-checkable years later.

`--loss-type weighted` switches the density loss to the high-density-weighted variant used to
counter over-smoothing. The script now records **three metrics per run**:
`final_val_mse`, `best_val_mse` (with `best_val_epoch`) and `test_mse_at_best_val` — the last
one is the standard "select on val, report test at that epoch" protocol, and it is what the
paper's tables quote.

**Why 5 seeds, not 3.** With the measured paired effect size (mean difference $7.4\times
10^{-4}$, sd $5.7\times10^{-4}$, Cohen's $d\approx1.31$), $n=3$ gives paired $t=2.26$ with
$p\approx0.15$ (not significant), whereas $n=5$ gives $t\approx2.92$ against a critical value
of $2.776$ at $p<0.05$. Five seeds is therefore the cheapest run that can turn the
physics-injection comparison from a trend into a significant result.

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

### Step 8 — the cross-simulator transfer probe (and why it fails)

```bash
python scripts/cross_scale_test.py --npz data_cache/camels_1M.npz \
  --grid data_cache/Grids_Mtot_Nbody_Astrid_1P_128_z=0.0.npy \
  --box 100.0 --n 50000 --epochs 50 --domain-adapt \
  --dump-preds outputs/cross_astrid_da_preds.npz \
  --out outputs/cross_astrid_da.json
```

`--dump-preds` writes the raw prediction/target arrays plus their z-scored versions, so the
transfer metrics can be **recomputed directly** instead of being inferred from a scalar MSE.
The script also emits `pearson_r`, `r_squared`, `normalised_mse`, the identity check
`mse_from_r_identity = 2(1-r)`, the raw standard deviations and a machine-readable `verdict`
(implemented in `src/laniakea_hmmp/evaluate/transfer.py`, unit-tested in
`tests/test_transfer_metrics.py`).

**Calibration for reading the normalised MSE** (both fields z-scored to unit variance):
perfect $\to 0$; predicting the mean $\to 1$; uncorrelated $\to 2$; and
$\mathrm{MSE}=2(1-r)$. The identity is withheld by the code when the prediction has
(near-)zero variance, because then z-scoring divides by $\sim\!0$ and the MSE degenerates to
exactly $1$ regardless of the target — a trap that would let a collapsed model look
"middling" rather than broken.

Measured (all from `outputs/cross_astrid*.json`, source = CAMELS $L25n256$ 1M-node graph,
target = Astrid $100$ Mpc/$h$ grid un-gridded to particles).

**Scalar-only runs** (made before `--dump-preds` existed; the `r` column is *inferred* from
$\mathrm{MSE}=2(1-r)$, not measured):

| probe | in-domain val MSE | cross-box MSE | inferred $r$ |
|---|---|---|---|
| absolute, $n=50{,}000$ | 0.0605 | **75.01** | --- |
| absolute, $n=5{,}000$ | 0.0606 | **73.19** | --- |
| z-score adapted, $n=50{,}000$ | 0.0606 | 2.25 | $-0.13$ |
| z-score adapted, $n=100{,}000$ | 0.0569 | 1.94 | $0.03$ |

**Re-run with `--dump-preds`** (fresh training runs, so the MSE differs slightly from the
scalar-only rows; `r` here is **directly measured**):

| probe | cross-box MSE | normalised MSE | **Pearson $r$** | $r^2$ | variance ratio |
|---|---|---|---|---|---|
| z-score adapted, $n=50{,}000$ | 2.0295 | 2.0296 | **$-0.0148$** | 0.00022 | **5.00** |

`identity_valid` is `true` and `mse_from_r_identity` ($2.02956$) reproduces
`normalised_mse` ($2.02956$) to five decimals, which is an internal consistency check on the
metric itself: for standardised fields the identity $\mathrm{MSE}=2(1-r)$ does hold here.

> **The `variance_ratio` column is a new and useful diagnostic.** It is
> $\mathrm{std}(\hat{y})/\mathrm{std}(y)$ on the *raw* (un-z-scored) fields, and at
> $n=50{,}000$ it is **5.0**: the cross-simulator prediction is roughly five times as
> dispersed as the target. So the failure has two separable components --- (i) the prediction
> is grossly mis-scaled, and (ii) even after z-scoring removes that mis-scaling, the residual
> correlation is $\approx 0$. Reporting only the normalised MSE would hide (i).

The transfer fails. We list the candidate causes, and we are explicit that **one probe
cannot disentangle them** --- that is why we call it a failure analysis rather than an
explanation.

1. **Representation/units (dominant, and mechanical).** The CMD grids store *absolute*
   mass fields ($M_{\rm tot}$), whose values span $\sim4\times10^{8}$ to
   $\sim2\times10^{15}$ in the file we used, whereas the CAMELS training target is a
   per-particle $\log(1+\delta)$ at $O(10^{-2})$. That is a $\sim17$-order-of-magnitude
   mismatch in target scale, so absolute regression cannot transfer regardless of the
   physics. This alone accounts for the $O(10^3)\times$ blow-up: it is a units failure
   before it is a physics failure.
2. **Box size.** $25$ vs $100$ Mpc/$h$ changes the correlation length *in units of the box*,
   so the same octree depth corresponds to a different physical scale and the far-field
   opening criterion resolves different structure.
3. **Redshift / epoch.** CAMELS `snapshot_014` is $z\approx6$ (early, comparatively linear);
   the Astrid field we used is $z=0$ (late, strongly non-linear). Clustering amplitude and
   the non-linear scale differ substantially.
4. **Simulator physics.** Astrid is a different, hydrodynamical-volume simulation, so
   baryonic effects and the effective matter clustering differ from the CAMELS N-body run.
5. **Target definition.** Our target is per-particle $\log(1+\delta)$; the un-gridded Astrid
   target is a *cell-density proxy* assigned to sampled particles. These are not the same
   quantity even at zero domain shift.

**The domain-adapted number is a negative result, not a success.** z-score normalisation
removes only the first two moments (mean/scale) of each field. Calibrate the scale as
follows: for standardised fields a perfect predictor scores MSE $=0$, a predictor that always
outputs the mean scores $1$, and a predictor uncorrelated with the target scores $2$. Our
values of $1.94$--$2.25$ therefore sit **between "predicts the mean" and "uncorrelated"**.
Since $\mathrm{MSE}=2(1-r)$ for standardised fields, they imply

| probe | normalised MSE | implied $r$ | implied $r^2$ |
|---|---|---|---|
| $n=100{,}000$ | 1.94 | 0.03 | 0.001 |
| $n=50{,}000$ | 2.25 | $-0.13$ | 0.016 |

i.e. **essentially no transfer; at the smaller sample the correlation is negative**, which is
worse than predicting the mean. An earlier version of the manuscript described this as the
model "recovering the structure/topology" of the Astrid field --- that was wrong and has been
removed. The experiment is reported as a failure, and its use here is only to separate the
mechanical units failure (cause 1) from the genuinely physical disagreements (causes 2--5).

**What would actually settle it.** Three probes, in increasing cost:
(a) same simulator, same box, different *sampling density* (isolates representation);
(b) same simulator, same box, different *snapshot/redshift* (isolates epoch);
(c) same redshift, different *box size* within CAMELS (isolates box).
Only (b) and (c) with a matched representation would test the physical claim.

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
