# Salvage assessment: what survives the 2M3 collapse

*Written 2026-09-12 session continuation. Scope: given that the density-reconstruction application was
withdrawn for a target leak, and given a separately reported GPU **memory** failure, classify every
result class in this repository by what it actually depends on, and say what can be kept.*

Read this beside `PROVENANCE.md` (number → artifact map) and `HANDOFF.md` §1–§2.

---

## 1. There are three independent defects, not one

They are routinely conflated because they arrived together. They are not the same failure and they do
not invalidate the same things.

| # | Defect | What it corrupts | What it does **not** touch |
|---|---|---|---|
| **D-leak** | Node features leaked the regression target (`x[:,0]` bit-identical to the label, `x[:,1]` a global constant) | Every **downstream learned** result: the 100K/500K/1M/2.3M baseline tables, the physics-vs-pure ablation, the hero figure, the cross-simulator transfer | Anything taking only **positions and masses** and scored against the brute-force sum |
| **D6 (tidal)** | The tidal tensor was built as `3dd^T/r^2 - I/r^3`, which is not the Jacobian of the force | Every **tidal** number predating the fix — but only tidal, and only before the fix | The force column; anything after the fix |
| **D-mem** | Reported GPU memory behaviour | The **2.3M feasibility** claim (see §3) | Pointwise **accuracy** at any N, if the particle set and θ are held fixed |

**The load-bearing observation:** D-leak is confined to the learned downstream task, and the operator
results never used it. `README.md` states this and it is verifiable from the code: the exact-force and
tidal comparisons consume `pos` and `mass` only, and their ground truth is the brute-force `O(N²)` sum
itself, not a simulated or learned target. So **the operator half of this paper is structurally
immune to the defect that killed the application half.**

---

## 2. Result classes, by dependency

| Result | Artifact | Depends on | Verdict |
|---|---|---|---|
| Exact-force agreement, complete operator, N=2000 (rel 0.019235, cos 0.999815) | `outputs/exact_nbody.json` | positions+masses, brute-force truth | **KEEP** |
| Sampled-query validation, force **and** Jacobian, N=10⁴→2.3M | `docs/provenance/sampled_validation/*` | positions+masses, brute-force truth | **KEEP** (post-D6 numbers only) |
| Multipole-order validation, force, `ratio·θ=1.171843±0.064655` | `outputs/multipole_order_sweep.json` | synthetic clouds + exact force | **KEEP**, with its synthetic scope stated |
| Tidal order shift (`≈0.860`, scatter 4.2%) | `outputs/multipole_order_sweep_tidal.json` | **post-D6 only** | **KEEP** if every value is from the fixed tensor |
| Acceptance-criterion fix (E1, `--opening-mode surface`) | `outputs/e1_camels_n100000_*_bigtheta.json` | positions+masses | **KEEP** |
| Eigenvalue / class-flip metrics (E2) | `outputs/e2_eigen_*` | positions+masses, **post-D6** | **KEEP** if post-D6 |
| Query-sampling error bars (E4) | `outputs/e4_seed*` | positions+masses | **KEEP** |
| VJP / adjoint gradient error (**E3**, this session) | `outputs/e3_sweep/*`, `outputs/e3_sweep_summary_p*.json` | positions+masses, synthetic clouds | **KEEP** (synthetic scope) |
| Single-cell geometry constant (E7) | `outputs/cell_geometry_constant.json` | analytic two-mass expansion + synthetic | **KEEP** |
| Peak memory to 2.3M (11794.97 MB / 3780.78 MB) | `outputs/memory_hmmp_2M3_*.json` | the GPU memory path | **AT RISK — see §3** |
| Forward-pass time scaling (20.2454×) | `outputs/scaling.json` | CPU/GPU wall clock | **KEEP**, already scoped as indicative |
| Conservation laws (momentum violated, energy not) | `outputs/conservation_drift.json` | positions+masses, leapfrog | **KEEP** |
| k-NN cutoff baseline | `outputs/knn_baseline.json` | positions+masses | **KEEP** |
| Density reconstruction (all variants) | `outputs/baseline_*`, `outputs/hmmp_pure_*`, `outputs/dist_*`, hero figure | **D-leak** | **WITHDRAWN — already out of the paper** |

**Reading of the table:** everything in the left column that survived is *operator- or
physics-level*, and its ground truth is the exact sum. The one genuinely at-risk item is the memory
claim — and note that it was **never an accuracy claim**: `README.md` says so in bold, twice.

---

## 3. The memory claim specifically

The paper's scale claim is a **feasibility** statement: the interaction list is the binding constraint
an `O(N²)` method cannot meet, and at 2.3M it is met inside one 80 GB device. Three things about that
measurement are worth recording, all verified by reading the code in this session:

### 3.1 `max_interactions` is an accuracy knob, not only a memory knob

`barnes_hut.py:362` breaks *out of the tree descent* once the kept-interaction count reaches the cap:

```python
if max_interactions is not None and total_kept >= max_interactions:
    break
```

Dropped interactions are not recovered. So the "uncapped" and "capped at 2.5M" rows in the memory
table are **two different operators with two different accuracies**, not two memory settings of one
operator. The README warns that they "must not be read as one function of N", which is right, but it
does not say that the cap *truncates the physics*. Any 2.3M number produced under the cap should be
labelled with the cap, and its accuracy was never measured at 2.3M.

### 3.2 `iter_interaction_batches` is dead code whose docstring overstates it

It is defined at `barnes_hut.py:387` and **called nowhere in the repository**. Its docstring says the
returned batches bound peak memory ("bounding peak memory"), but the implementation calls
`build_interaction_list()` **without** `max_interactions` — materialising the entire list — and only
then slices it:

```python
fs, fc, ns, nc = tree.build_interaction_list(theta=theta, device=device, ...)  # full list
for b in range(0, max(fs.numel(), ns.numel()), chunk_size):                    # slice afterwards
```

At 2.3M that is the full ~136M-entry list in memory regardless of `chunk_size`. So the function does
**not** bound peak memory; it bounds only the size of each yielded batch. Nothing currently depends on
it, but it is exactly the shape of trap that produces a mystery memory blow-up if it is ever wired in
— and its own inline comment concedes the point ("Collect the whole frontier with one full descent").
The `total` variable it computes is also unused.

### 3.3 The memory metric cannot be reproduced anywhere but the GPU box

`benchmark_memory.py:91` returns `float("nan")` when no CUDA device is present:

```python
peak = float("nan")  # memory only measurable on GPU
```

So of all the numbers in this repository, the one carrying the headline **scale** claim is the only one
that cannot be checked locally, and the only one with no CPU fallback. (`measure()` does correctly call
`reset_peak_memory_stats()` per run, so the per-N peaks are not a running maximum — that part is sound.)

---

## 4. What to do about the memory failure

**If a leak inflated the reported peaks:** the feasibility claim is *stronger* than reported, and the
numbers need re-measuring, not retracting. Re-run `scripts/benchmark_memory.py` with the leak fixed,
uncapped and capped, and re-state the table. Nothing else in the paper moves.

**If a leak made an infeasible configuration look feasible:** the 2.3M *memory* claim goes, and with
it the word "at 2.3M" in the title's scale clause. **The accuracy results do not go with it** — they
are `O(Q·N)` sampled-query comparisons that ran to completion and whose reference is the brute-force
sum. The paper degrades from "validated at 2.3M and shown to fit" to "validated at 2.3M", which is
still a first-of-its-kind scale for exact validation.

Either way: **do not re-run the 40 GPU-hours.** The expensive campaign was the reconstruction task,
which is withdrawn for D-leak and is unrecoverable regardless of the memory question. The operator
campaign is cheap in comparison and is what the paper now rests on.

---

## 5. Bottom line

- The **operator and physics results survive in full**, because their only inputs are positions and
  masses and their only ground truth is the exact sum. That is most of the paper.
- The **memory claim is the single at-risk item**, and it was always a feasibility rather than an
  accuracy statement.
- The **withdrawn reconstruction work cannot be salvaged** and should stay withdrawn: it is not a
  memory casualty, it is a measurement that never measured the intended thing.
- The honest framing already in the paper is the asset here. A reviewer who reads
  `app:provenance` learns that this project found and disclosed its own defects; that is worth more
  than any single table, and it is the part that transfers to the next direction.
