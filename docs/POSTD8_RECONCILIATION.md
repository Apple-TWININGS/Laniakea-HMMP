# Post-D8 reconciliation: every manuscript number, old vs new

*Measured 2026-09-13 on the AutoDL 4xA800 instance, with the post-defect-D8 tree.*

Defect D8 (the octree's recorded cell centres were offset by a full cell side) changed the tree, so
every number that passes through it had to be re-measured. This is that ledger. It is written as
tables because the point is to make it mechanical to update the manuscript and impossible to update
it from memory.

**Status key:** ✅ verified and ready · ⚠️ measured but not directly comparable to the published
form · ⏳ running · ❌ known to invalidate a claim

---

## 0. The gate everything else depends on

| check | expected | measured | verdict |
|---|---|---|---|
| post-D8 exact N-body anchor, synthetic `N=2000`, `θ=0.5` | rel `0.001996`, cos `0.999998` | **rel `0.001995606`, cos `0.999998093`** | ✅ reproduced to 6 s.f. |
| synthetic order constant (force) | `2.374879 ± 0.117030`, scatter `4.93%` | **`2.374997`, std `0.117154`, scatter `4.9328%`** | ✅ reproduced to `5e-5` |

Two anchors reproducing at this precision is what licenses treating the rest of this table as a
re-measurement of the same pipeline rather than as a new experiment.

---

## 1. `tab:sampled` — the scale table ❌ (claims change)

Per-node **mean** relative error, both sides. Comparing the new `global_rel_err` against the old
`mean` would have shown a spurious `57x`, so the statistic is matched explicitly.

### `p=0` (monopole far field)

| `N` | `Q` | force old → new | × | tidal old → new | × |
|---|---|---|---|---|---|
| 10,000 | 512 | 0.027775 → **0.002834** | 9.8 | 0.124150 → **0.007310** | 17.0 |
| 100,000 | 2,048 | 0.025732 → **0.001990** | 12.9 | 0.127748 → **0.008233** | 15.5 |
| 1,000,000 | 2,048 | 0.025610 → **0.001716** | 14.9 | 0.139563 → **0.008306** | 16.8 |
| 2,300,000 | 1,024 | 0.024929 → **0.001666** | 15.0 | 0.136239 → **0.009149** | 14.9 |
| 2,300,000 | 2,048 | 0.024071 → **0.001704** | 14.1 | 0.140502 → **0.009005** | 15.6 |
| **16,777,216** | 1,024 | *(new)* **0.001613** | — | *(new)* **0.017358** | — |

### `p=1` (monopole + quadrupole)

| `N` | `Q` | force old → new | × | tidal old → new | × |
|---|---|---|---|---|---|
| 10,000 | 512 | 0.017023 → **0.000799** | 21.3 | 0.088616 → **0.002337** | 37.9 |
| 100,000 | 2,048 | 0.016752 → **0.000528** | 31.8 | 0.092640 → **0.002687** | 34.5 |
| 1,000,000 | 2,048 | 0.016854 → **0.000427** | 39.5 | 0.100769 → **0.002618** | 38.5 |
| 2,300,000 | 1,024 | 0.016369 → **0.000395** | 41.4 | 0.100418 → **0.002886** | 34.8 |
| 2,300,000 | 2,048 | 0.016028 → **0.000424** | 37.8 | 0.100757 → **0.002976** | 33.9 |
| **16,777,216** | 1,024 | *(new)* **0.000588** | — | *(new)* **0.009400** | — |

### Three claims drawn from this table, all now false

| claim | old | post-D8 | verdict |
|---|---|---|---|
| accuracy independent of `N` | "moves by 15% either way" over `230x` | force varies **1.7x** (p=0), **2.0x** (p=1) over **1678x**, improving with N | ❌ |
| second derivative `5`–`6x` worse than force | flat `5`–`6x` | **2.6–5.5x** (p=0), **2.9–7.3x** (p=1), rising to **10.8x / 16.0x** at 16.7M | ❌ |
| quadrupole improves by `1.4`–`1.5x` | `1.4`–`1.5x` | **3.0–4.2x** force, **3.0–3.2x** tidal | ❌ |
| force direction cosine "degrades to 0.9996430 at 2.3M" | degrading | **0.999999–1.000000 at every N**, no trend | ❌ |

The old `N`-independence was an artefact of D8: its error was large enough to flatten every row to
~0.025 and hide the trend. Likewise the quadrupole's value was understated because D8's error swamped
the very term the quadrupole removes.

---

## 2. Synthetic multipole-order shift ❌ (tidal claim reverses)

| quantity | manuscript | post-D8 | verdict |
|---|---|---|---|
| force product `ratio·θ` | `2.374879 ± 0.117030`, scatter `4.93%` | **`2.374997`, std `0.117154`, scatter `4.9328%`** | ✅ unchanged |
| **tidal product `ratio·θ`** | **`1.774`, scatter `2.9%`** | **`1.522`, scatter `9.66%`** | ❌ **moved −14%, 3.3x less stable** |
| force scatter, same script | `4.3%` | **`2.78%`** | ⚠️ script-dependent |
| tidal product, **absolute** | — | `0.672 ± 0.449`, scatter **`66.8%`** | ❌ not constant at all |
| `θ`-power, force | `2.98` abs / `3.23` rel | **`3.364` abs / `3.177` rel** | ⚠️ |
| `θ`-power, tidal | `3.39` abs / `3.56` rel | **`3.539` abs / `3.544` rel** | ⚠️ |

**The manuscript's ordering claim reverses.** It states that the tidal order shift is *more* stable
than the force's (`2.9%` against `4.3%`). Post-D8 the tidal shift is the *less* stable of the two
(`9.66%` against `2.78%`). The absolute-vs-relative split is the one ERRATA F4 flagged, and the
absolute tidal product is not constant under any reading.

---

## 2b. The same sweep on real CAMELS data ❌ (the tidal shift collapses at scale)

`scripts/sweep_multipole_order_tidal_camels.py`, post-D8. `ratio·theta`, mean and relative scatter
over the theta range.

| `N` | force product | force scatter | tidal product | tidal scatter |
|---|---|---|---|---|
| 100,000 | 3.249 | 15.7% | 1.758 | **3.94%** |
| 1,000,000 | 3.743 | 24.4% | 1.351 | **35.7%** |
| 2,300,000 | 3.318 | 23.5% | 1.121 | **53.9%** |

Two findings, and the second is new.

1. **The product is not constant on real data at any `N`** (15.7–24.4% force, 3.9–53.9% tidal), while
   on controlled synthetic clouds it is stable to 4.93% (force) and 9.66% (tidal). The manuscript
   already says the constant is distribution-dependent ✅; these numbers quantify it.
2. **The second-derivative order shift collapses with `N` on real data.** Its scatter goes
   `3.94% -> 35.7% -> 53.9%` from `10^{5}` to `2.3 x 10^{6}`, so at the scale the paper cares about
   the tidal order shift is **statistically meaningless**, not merely noisy. The manuscript's claim
   that "the order shift survives differentiation" holds on synthetic clouds and at `10^{5}`, and
   **fails at 2.3M**.

Also note the absolute/relative split again: the synthetic absolute tidal product is
`0.672 +- 0.449` (66.8% scatter) while the relative one is `1.522 +- 0.147` (9.66%). Only the
relative form has any stability, which is consistent with the force/tidal powers quoted in the
manuscript being the *relative* ones (`3.23`/`3.56`), not the absolute ones (`2.98`/`3.39`).

---

## 3. Peak memory ⚠️ (new scale, published N not yet re-run)

| `N` | cap | hmmp peak old | hmmp peak new |
|---|---|---|---|
| 10,000 | 2.5M | — | **195.5 MB** |
| 50,000 | 2.5M | — | **722.2 MB** |
| 100,000 | 2.5M | — | **691.6 MB** |
| 10,000 | uncapped | — | **195.5 MB** |
| 50,000 | uncapped | — | **1010.9 MB** |
| 100,000 | uncapped | — | **2202.0 MB** |
| **16,777,216** | 2.5M | — | **26,599 MB (26.6 GB)** |
| 2,300,000 | 2.5M | `3780.78` | ⏳ not yet re-run at the published size |
| 2,300,000 | uncapped | `11794.97` | ⏳ not yet re-run at the published size |

The 16.7M row is new: a `2.5M`-interaction cap holds 16.7M particles on one 80 GB device in 26.6 GB.
**The two rows the manuscript actually quotes are still missing**, so the memory clause is not yet
re-established.

---

## 4. The second-derivative bound ❌ (verification fails at scale)

The object the paper is built on. Checked on the *actual* admitted cells of the real snapshots.

| scale | criterion | `max a/r` | `max a/size` | `a ≥ r` count | bound holds? |
|---|---|---|---|---|---|
| 2.3M | com | 0.563 | 1.245 | 0 | **2 / 2048 nodes violated** |
| 2.3M | center | 0.750 | 1.245 | 0 | not run |
| 2.3M | surface | 0.450 | 1.245 | 0 | not run |
| 16.7M | com | 0.604 | 1.274 | 0 | not run |
| synthetic 4k | com | 0.523 | 1.068 | 0 | ✅ 0 / 64 violated |
| synthetic 50k | com | — | — | — | ✅ 0 / 512 violated |

**The geometry explanation is ruled out.** `a/r` stays below 0.75 everywhere (the Laplace series needs
`< 1`), there are zero interactions with `a ≥ r`, and `a/size` stays below `sqrt(3) = 1.732` at every
scale and every criterion — so the D8 invariant holds and the closed-form safety lines in
`sec:criteria` keep their premise. **The `2/2048` violation is therefore a defect in the bound or in
its measurement, not in the tree.**

Looseess where it does hold: median `32.6x` at 2.3M (min `0.767` at the two violations, max `111x`),
`185.9x` at synthetic 4k, `305.9x` at CAMELS 20k. Trend `183x → 267x → 306x` across datasets: **the
factor is dataset-dependent and must be quoted per dataset.**

---

## 4b. Physical fidelity of the second derivative ⚠️ (in the good direction, but not like-for-like)

`scripts/eval_tidal_eigenmetrics.py`, post-D8, CAMELS, `Q=4096`.

| `N` | `eig_rel_err` mean | `eig_rel_err` max | principal-axis angle p95 | angle median | max | separated fraction |
|---|---|---|---|---|---|---|
| 100,000 | 0.0001–0.0117 | 0.0032–0.392 | **0.034–2.61 deg** | 0.0–0.35 | 89.99 | 0.395 |
| 2,300,000 | 0.0002–0.0129 | 0.0031–0.279 | **0.034–2.56 deg** | 0.0–0.43 | 90.00 | 0.295 |

**The manuscript says the worst-conditioned 5% have their principal axis wrong by more than 6
degrees. Post-D8 the 95th percentile is 0.034–2.56 degrees at every setting we ran — under a
quarter of the quoted figure.** ⚠️ Not like-for-like though: these runs used the default
`opening_mode=center` while the manuscript's table uses `com`, so they must be re-run before the
claim is rewritten. The `max` of ~90 degrees is the degenerate case where the axis is undefined, not
a large error, and `separated_fraction` (0.295–0.395) is the fraction of nodes where two eigenvalues
are separated enough for an axis to exist at all.

---

## 5. The withdrawn density-reconstruction task — a floor that reframes it

`train_real.py:167` builds the target as `log1p(true_density.clamp_min(1e-6))`. On that transform the
**constant-mean floor** (the MSE of learning nothing) is

```
Var(log1p(density)) = 0.032223
   n=100,000 : 0.032169      n=1,000,000 : 0.032153      n=2,300,000 : 0.032223
```

**N-independent**, which makes cross-N comparison fair. Against it:

| run | `N` | reported mse | vs floor |
|---|---|---|---|
| `tr0`–`tr3` (Aug, leaked features) | 2,300,000 | 0.0248 | **−23.0%** |
| `tr_2M3_cos` (Aug, leaked) | 2,300,000 | 0.025172 | **−21.9%** |
| `tr_1M_100` (Aug) | 1,000,000 | 0.055122 | **+71.1%** |
| matched control, hmmp (leak-free) | 100,000 | 0.030101 | −6.6% |
| matched control, graph_transformer | 100,000 | 0.030553 | −5.2% |
| matched control, clustergcn | 100,000 | 0.031948 | −0.9% |
| matched control, uvnet3d | 100,000 | 0.486430 | +1410% |
| matched control, graphsage | 100,000 | 32.227955 | +99916% |

The manuscript's PROVENANCE figure "constant-mean floor `0.031807`" is **consistent** with `0.032223`
(subsample and split differ) ✅.

**What this means.** The August 2.3M runs beat the floor by 22–23%; every *leak-free* control ran at
`100k`, where the operator beats it by only 6.6%. **Nobody ever ran the leak-free configuration at
2.3M**, and larger `N` should legitimately help, because each node's density is constrained by more
neighbours. So `−23%` is not automatically a leak signature. ⏳ The A/B is running.

---

## 6. Still open

| item | state |
|---|---|
| `tab:vjp` (E3) | ⚠️ re-run needs **12 seeds per cell** (the published form is a median/max over 12); the completed grid has 1 seed. Also synthetic, so the tree changed. |
| `tab:eigen` | ⚠️ completed, but the run used the default `opening_mode=center` while the manuscript table uses `com`; metrics are nested and not yet extracted |
| CAMELS order sweeps | ✅ artifacts exist at 100k / 1M / 2.3M; values not yet extracted into this ledger |
| conservation drift, k-NN baseline, `agg_vs_percell`, determinism | partial |
| float64 precision test of the 2 bound violations | ❌ died when the driving SSH session timed out; must be re-run |
| leak-free training at 2.3M | ⏳ running |

---

## 7. How to read this document

Two anchors reproduce to `5e-5` and six figures, which is why the rest is a re-measurement rather
than a new experiment. Six manuscript claims do not survive it, and **five of the six are not
failures of the work — they are the removal of defect D8**, which had been dominating every number
and hiding the real behaviour: the operator is `10`–`41x` more accurate than the manuscript says, its
tidal penalty *grows* with `N`, its quadrupole is worth `3`–`4x` rather than `1.4x`, and its accuracy
still tracks `N` weakly. The sixth — the bound's `2/2048` violation — is a genuine open defect, and
the audit that isolates it from the geometry is itself a new result.
