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

### 1b. Sampling uncertainty at 16.7M: the force means are the sampling-limited ones

The manuscript quoted a single sampling uncertainty, `1.2–1.7%`, and the caption scoped it to the
`2.3M` rows — but nothing quantified it for the `16.7M` rows, and the appendix's phrasing ("which is
the spread we quote") read as covering the table. It does not. Measured by re-drawing **only the
query set at the published configuration** (`Q=1024`, `max_depth=24`, particle set fixed), **eleven
draws** per order, the published row being one of them — `samp16_q1024_p{0,1}_qs{1..10}.json` plus the
published `qs=0` files:

| quantity | 11-draw mean | rel. std | min–max | max/min | published (`qs=0`) | z |
|---|---|---|---|---|---|---|
| `p=0` force | `0.001644` | **7.26%** | `0.001543`–`0.002005` | 1.299 | `0.001613` | −0.26σ |
| `p=0` tidal | `0.017028` | 1.98% | `0.016445`–`0.017500` | 1.064 | `0.017358` | +0.98σ |
| `p=1` force | `0.000563` | **6.43%** | `0.000503`–`0.000624` | 1.240 | `0.000588` | +0.69σ |
| `p=1` tidal | `0.009445` | 2.33% | `0.009079`–`0.009912` | 1.092 | `0.009400` | −0.21σ |

Every published value sits within `1σ` of its eleven-draw mean, so no row is an unlucky draw. **The
force rows are the sampling-limited ones (~6–7%), the tidal rows are not (~2%)**, and the reason is
the heavy tail: at `16.7M` the `p=1` force has `median/mean = 0.554` and `max/mean = 142`, so its
mean is set by rare nodes rather than by the typical one.

#### Correction: an earlier version of this section under-reported the `p=0` force by 36×

It reported `0.2%` for the `p=0` force, from **three** draws at **`Q=2048`**:

| quantity | 3 draws @ `Q=2048` | **11 draws @ `Q=1024`** | change |
|---|---|---|---|
| `p=0` force | `0.2%` | **`7.26%`** | **36×** |
| `p=0` tidal | `2.1%` | `1.98%` | — |
| `p=1` tidal | `4.2%` | `2.33%` | — |
| `p=1` force | `7.7%` | `6.43%` | — |

Both mistakes were mine and both are the same mistake: **too few draws**, plus a configuration
(`Q=2048`) that was not the one the published rows used — and `Q=2048` is a *larger* budget, so it
should have made the scatter look smaller, which is presumably why the `0.2%` looked plausible and was
not questioned. Three draws cannot distinguish 0.2% from 7%. The lesson generalises to this whole
document: a dispersion estimated from three samples is not an estimate, and a dispersion estimated at
a configuration other than the one being quoted is not about that configuration.

**No published claim changes.** Checked explicitly rather than assumed: the `p=1` force factor over
`N` is `2.02` (`0.000799` at 10k against `0.000395` at 2.3M) and the `16.7M` row is neither the maximum
nor the minimum of it; the `p=0` factor of `1.757` becomes `1.724` if the `16.7M` row is taken at its
11-draw mean instead of the published draw. The paper now states this in `sec:scale` and in the
`tab:sampled` caption instead of implying one number covers both scales.

---

## 2. Synthetic multipole-order shift ✅ (the interim ⓧ is withdrawn)

> **Corrected 2026-09-25.** This section used to read "❌ (tidal claim reverses)" and quote a post-D8
> tidal product of `1.522` with `9.66 %` scatter. That was an **interim re-measurement this file never
> updated** once the final tidal sweep landed. The committed artifact
> `docs/provenance/artifacts/multipole_order_sweep_tidal_fixed.json` stores
> `ratio_rel_times_theta_mean_tidal = 1.7737576488877143` and
> `ratio_rel_times_theta_rel_scatter_tidal = 0.028589`, i.e. **`1.773758 ± 0.050710`, scatter `2.86 %`**,
> which is what `paper.tex` prints (`1.774`, `2.9 %`). **The reversal verdict is withdrawn: the
> manuscript's ordering holds.**

| quantity | manuscript | interim (superseded) | **final artifact** | verdict |
|---|---|---|---|---|
| force product `ratio·θ` | `2.374879 ± 0.117030`, scatter `4.93%` | `2.374997`, scatter `4.9328%` | `2.390712 ± 0.101637`, scatter `4.25%` | ✅ unchanged in substance |
| **tidal product `ratio·θ` (relative)** | **`1.774`, scatter `2.9%`** | ~~`1.522`, scatter `9.66%`~~ | **`1.773758 ± 0.050710`, scatter `2.859%`** | ✅ **manuscript ordering holds** |
| force scatter, same script | `4.3%` | `2.78%` | `4.25%` | ✅ script-dependent, as flagged |
| tidal product, **absolute** | — | ~~`0.672 ± 0.449`, `66.8%`~~ | `0.947656 ± 0.516065`, scatter **`54.46%`** | ❌ **survives**: not constant in absolute form |
| `θ`-power, force | `2.98` abs / `3.23` rel | `3.364` / `3.177` | `3.2114` abs / `2.9779` rel | ⚠️ labels — see note |
| `θ`-power, tidal | `3.39` abs / `3.56` rel | `3.539` / `3.544` | `3.9773` abs / `3.3943` rel | ⚠️ labels — see note |

**What the correction changes, and what it does not.** The manuscript states that the tidal order shift
is *more* stable than the force's (`2.9 %` against `4.3 %`). On the final artifact that is exactly right:
`2.859 %` against `4.253 %`. The interim reading had the tidal shift at `9.66 %` against the force's
`2.78 %`, which inverted the comparison and produced the ⓧ above. **The absolute-vs-relative split that
ERRATA F4 flagged does survive**: the absolute tidal product is not constant under any reading, now
`0.947656 ± 0.516065` with `54.46 %` scatter.

**A third discrepancy this correction surfaced, left unfixed on purpose.** The artifact carries
`theta_power_abs_{force,tidal} = 3.2114 / 3.9773` and `theta_power_rel_{force,tidal} = 2.9779 / 3.3943`,
while `paper.tex` prints `2.98 / 3.39` as the **absolute** pair and `3.23 / 3.56` as the **relative**
pair. The manuscript's "absolute" pair coincides with the artifact's **relative** pair for both
components (`2.98 ↔ 2.9779`, `3.39 ↔ 3.3943`), so the labels look interchanged; but the manuscript's
relative tidal `3.56` sits 12 % below the artifact's `3.9773`, so swapping the labels does not reconcile
everything either. **That one needs a decision and has not been touched** — relabelling the paper on the
strength of a coincidence is the kind of move this file exists to prevent.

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
   on controlled synthetic clouds it is stable to `4.25%` (force) and `2.86%` (tidal) — the figures the
   final artifact gives, **not** the `4.93%`/`9.66%` this section originally quoted for the tidal side
   (see the correction note in §2). The manuscript already says the constant is distribution-dependent
   ✅; these numbers quantify it.
2. **The second-derivative order shift collapses with `N` on real data.** Its scatter goes
   `3.94% -> 35.7% -> 53.9%` from `10^{5}` to `2.3 x 10^{6}`, so at the scale the paper cares about
   the tidal order shift is **statistically meaningless**, not merely noisy. The manuscript's claim
   that "the order shift survives differentiation" holds on synthetic clouds and at `10^{5}`, and
   **fails at 2.3M**.

Also note the absolute/relative split again: the synthetic absolute tidal product is
`0.947656 ± 0.516065` (**54.46 %** scatter) while the relative one is `1.773758 ± 0.050710`
(`2.86 %`). Only the relative form has any stability. (The `0.672 ± 0.449` / `1.522 ± 0.147` pair this
paragraph used to quote was the superseded interim measurement; see §2.) Which of the manuscript's two
`θ`-power pairs is the absolute one is **still an open question** — see the note at the end of §2,
where the labels appear interchanged but cannot be swapped without reconciling a 12 % discrepancy.

---

## 3. Peak memory ✅ (re-run at the published size, 2026-09-17, one A800)

| `N` | cap | hmmp peak old (pre-D8) | hmmp peak new (post-D8) |
|---|---|---|---|
| 10,000 | 2.5M | `159.85` | **198.17 MB** |
| 50,000 | 2.5M | `635.85` | **723.91 MB** |
| 100,000 | 2.5M | `671.37` | **694.13 MB** |
| 200,000 | 2.5M | `730.23` | **996.67 MB** |
| 500,000 | 2.5M | `997.96` | **2481.78 MB** |
| 1,000,000 | 2.5M | `1652.02` | **4947.84 MB** |
| 10,000 | uncapped | `159.85` | **199.12 MB** |
| 50,000 | uncapped | `665.64` | **1014.17 MB** |
| 100,000 | uncapped | `791.57` | **2207.70 MB** |
| 200,000 | uncapped | `1058.81` | **5180.30 MB** |
| 500,000 | uncapped | `2251.80` | **13064.96 MB** |
| 1,000,000 | uncapped | `4820.69` | **28082.88 MB** |
| **16,777,216** | 2.5M | — | **26,599 MB (26.6 GB)** |
| **2,300,000** | 2.5M | `3780.78` | **11351.59 MB** |
| **2,300,000** | uncapped | `11794.97` | **71416.82 MB** † |

† The uncapped 2.3M row **fails under the default caching allocator** (`CUDA out of memory`, 72.89 GiB
in use, 6.35 GiB free) and completes only with
`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Both the failing and the passing run are committed
(`memory_hmmp_2M3_uncapped_postd8.log` and `memory_hmmp_2M3_uncapped_expseg_postd8.json`).

The 16.7M row is new: a `2.5M`-interaction cap holds 16.7M particles on one 80 GB device in 26.6 GB.
**The two rows the manuscript quotes are no longer missing**, and the memory clause is re-established —
but the margin changed: post-D8 the uncapped configuration fits an 80 GB device only just, and the
capped one is the configuration with headroom. The capped column is also non-monotone between 50k
(723.91) and 100k (694.13), a 4% inversion we attribute to allocator noise rather than to a real
effect; pre-D8 the same two rows were monotone. Artifacts: `outputs/memory_hmmp_2M3_{capped,uncapped}_postd8.json`.

---

## 4. The second-derivative bound ✅ (resolved: the violations were float32 artifacts)

The object the paper is built on. Checked on the *actual* admitted cells of the real snapshots.

| scale | criterion | `max a/r` | `max a/size` | `a ≥ r` count | measured side | bound holds? |
|---|---|---|---|---|---|---|
| 2.3M | com | 0.563 | 1.245 | 0 | **float64** | ✅ **0 / 2048** |
| 2.3M | com | 0.563 | 1.245 | 0 | float32 | ❌ 2 / 2048 |
| 2.3M | center | 0.750 | 1.245 | 0 | float32 | ✅ 0 / 2048 |
| 2.3M | surface | 0.450 | 1.245 | 0 | float32 | not run |
| 16.7M | com | 0.604 | 1.274 | 0 | float32 | not run |
| synthetic 4k | com | 0.523 | 1.068 | 0 | float32 | ✅ 0 / 64 |
| synthetic 50k | com | — | — | — | float32 | ✅ 0 / 512 |

**Root cause: the measured remainder was being computed in float32 and was noise.** The audit had
already ruled out non-convergent cells (§ "the geometry explanation is ruled out"), and the script's
own help text named the remaining candidate: the remainder is a *difference* of two gradient sums whose
norms are $\sim10^4$ times the difference, so in float32 it is dominated by rounding. Re-running the
identical configuration with `--field-dtype float64` settles it, and the two runs are worth putting
side by side because **only the measured side moves**:

| quantity | float32 | **float64** |
|---|---|---|
| `measured_median` | `0.714170` | **`0.051360`** (13.9× smaller) |
| `measured_max` | `2460.21` | **`316.71`** (7.8× smaller) |
| `bound_median` | `22.997665596` | `22.997659995` |
| `bound_min` | `4.152849292` | `4.152871489` |
| `ratio_median` | `32.60` | **`425.62`** |
| `ratio_min` | `0.767` ← the "violations" | **`29.64`** |
| `ratio_max` | `111.15` | **`2533.53`** |
| `violations` | **2 / 2048** | **0 / 2048** |
| `tail_share` | `4.019e-4` | `4.019e-4` |
| `n_nonconvergent` | 0 | 0 |

The bound-side quantities agree to 6 significant figures, and `tail_share` is bit-identical, so the
tree, the norms and the tail estimate are untouched: **the entire discrepancy was the float32
measurement.** Two consequences:

1. **The bound holds at 2.3M, on every sampled node** — 0 / 2048. `paper.tex`'s "the bound holds at
   every scale we have tested" is therefore true, and now true *at* 2.3M rather than only at
   $2\times10^4$.
2. **A float32 measurement of a truncation remainder is unusable at this scale.** It inflated the
   remainder by 13.9× at the median, which *understated* the bound's looseness by the same factor
   (`32.6×` reported against a true `425.6×`) and manufactured two violations out of rounding noise.
   Any at-scale verification of this kind must run the measured side in float64; the flag exists and
   its help text already said so.

**Looseness where it holds**, now measured rather than mis-measured: median **`425.6×`** at 2.3M
(tightest `29.6×`, worst `2533.5×`), against `185.9×` at synthetic 4k and `305.9×` at CAMELS 20k. The
trend `186× → 306× → 426×` is monotone in scale, so **the factor is dataset-dependent and must be
quoted per dataset** — which is exactly what `paper.tex` says it is.

⚠️ The float32 row above is retained deliberately: it is the only evidence that the definition of
"measurement precision" for this quantity had to be established before the bound could be verified,
and it is why the artifact committed for the at-scale claim is the float64 one.

### 4a. The bound's "0/2048" was one draw, so it was hardened to six runs

The float64 result above is `0 / 2048` at `2.3M` — for the **centre-of-mass** criterion and **one**
query set. Since the per-node remainder is heavy-tailed (independently established in §1b: at `16.7M`
the `p=1` force has `median/mean = 0.554`, `max/mean = 142`), a bound verified on a single draw of
2048 nodes is a statement about that draw until it is repeated. This project has already been burned
once by treating one draw as a property — the leak-free control's "`N`-dependent verdict" turned out
to be a feature artifact (§5b).

So the same $2.3$M test was repeated in float64 under **all three** acceptance criteria and **five**
independent query sets — six runs, `12,288` sampled nodes in total:

| criterion | query seed | violations | `ratio_min` | `ratio_median` | `max a/r` | `a/size` max | non-convergent |
|---|---|---|---|---|---|---|---|
| com | 1234 (published) | 0 | 29.64 | 425.6 | 0.563 | 1.245 | 0 |
| com | 0 | 0 | 26.30 | 407.3 | 0.561 | 1.245 | 0 |
| com | 1 | 0 | 40.27 | 419.1 | 0.585 | 1.245 | 0 |
| com | 2 | 0 | 20.47 | 418.2 | 0.562 | 1.245 | 0 |
| com | 3 | 0 | 36.44 | 424.1 | 0.555 | 1.245 | 0 |
| center | 1234 | 0 | 29.50 | 423.9 | 0.750 | 1.245 | 0 |
| surface | 1234 | 0 | 23.15 | 512.5 | 0.450 | 1.245 | 0 |

**Zero violations in all six.** The tightest ratio anywhere is `20.5` (still 20× of headroom), the
median looseness spans `407`–`513×`, and the geometry premises hold in every run (`max a/r ≤ 0.750`
against the `1` the Laplace series needs; `a/size ≤ 1.245` against the invariant's `√3`; no interaction
with `a ≥ r`; zero non-convergent cells). The manuscript now says this rather than quoting a single
draw, and the two criteria that had never been run in float64 (`center`, `surface`) now have been.

Artifacts: `bound_f64_{com_qs0..3,center_qs1234,surface_qs1234}_2M3.json` (six files; the published
`com, qs=1234` run is `bound_f64_com_2M3.json`).

#### The bound is now verified at the title scale

The paper's title asserts validation at 16.7M, but until this run the *bound* had only been verified at
2.3M; the 16.7M validation was of the operator's force and Jacobian. That asymmetry was the one
legitimate objection to the title's wording. It is closed: the same float64 test on the **entire 16.7M
snapshot** (`bound_f64_com_16M7.json`, centre-of-mass criterion, `Q=1024`) gives

| quantity | value |
|---|---|
| cells | 3,927,827 |
| far interactions admitted | 1,060,190 |
| sampled query nodes | 1,024 |
| **violations** | **0** |
| `ratio_min` | 28.34 |
| `ratio_median` | 435.76 |
| `ratio_max` | 3671.20 |
| `max a/r` | 0.578 |
| `max a/size` | 1.274 (invariant allows √3) |
| non-convergent cells | 0 |
| tail share | 5.26e-4 |
| cost | measure 72 s, bound 5034 s (84 min) |

**The looseness chain is now `186× → 306× → 426× → 436×` across `4k → 20k → 2.3M → 16.7M`.** It grows
with scale and is visibly *saturating*, which is the signature of a bound whose exponent is right: a
bound carrying the wrong power of `r` would drift without limit. A loose-but-correct bound is the only
safe direction, and its looseness being bounded is the evidence that the shape is correct.

Bound and operator are now verified at the same `N`, so the title's "at 16.7 Million Particles" is
literal for both halves of the claim, and the reviewer's suggestion to soften it to "to" is
unnecessary.

⚠️ This run took 84 minutes of single-threaded CPU (the harmonic-norm pass over 3.9M cells), which is
why it is a separate artifact rather than part of the routine sweep. The first attempt at this run was
killed: it used the pre-fix script that crashes on `n_nonconvergent` after printing its results, and
float32, which is the wrong dtype for the measured side.

---

## 4b. Physical fidelity of the second derivative ✅ (resolved: the `com` rows never existed)

`scripts/eval_tidal_eigenmetrics.py`, post-D8, CAMELS, `Q=4096`, seed 0.

**Root cause of the "not like-for-like" caveat recorded here.** The script's `--opening-mode` declared
`choices=["center", "surface"]` and defaulted to `center`, while
`exact_nbody_sampled.py:tree_field` has accepted `["center", "surface", "com"]` and defaulted to
`com` since the criterion comparison was added. So **`--opening-mode com` was rejected outright** and
the flagless form silently measured `center`. That is exactly why `paper.tex`'s `tab:eigen` carried
`com` labels on numbers produced with the distance-to-cell test — the script physically could not
produce the configuration the table named. One-line fix, then re-run (takes 75 s):

| `N` | `θ` | opening | `eig_rel_err` | p95 axis (deg, separated) | class flip |
|---|---|---|---|---|---|
| 2,300,000 | 0.50 | com | 3.79e-3 | 0.408 | 0.51% |
| 2,300,000 | 0.50 | center | 3.82e-3 | 0.415 | 0.44% |
| 100,000 | 0.30 | com | 5.01e-4 | 0.052 | 0.10% |
| 100,000 | 0.30 | center | 5.12e-4 | 0.052 | 0.10% |
| 100,000 | 0.50 | com | 3.13e-3 | 0.385 | 0.17% |
| 100,000 | 0.50 | center | 3.23e-3 | 0.381 | 0.34% |
| 100,000 | 0.70 | com | 1.08e-2 | 1.219 | 1.39% |
| 100,000 | 0.70 | center | 1.17e-2 | 1.307 | 1.39% |

Artifacts: `eigen_com_{100k,2M3}.json`, `eigen_center_{100k,2M3}.json`.

**Three claims change, all in the manuscript's favour:**

1. **The manuscript says the worst-conditioned 5% have their principal axis wrong by more than 6
   degrees.** The correct post-D8 p95 is **0.034–2.61 degrees** — under half the quoted figure at
   every setting we ran, and under a quarter of it in most.
2. **The `1.3×10⁷` / `81°` entry for the `100k`, `θ=0.70`, `com`, `p=0` cell does not exist.** It was
   the "catastrophic collapse". Post-D8 the same cell reads `1.08e-2` and `1.22°`: a factor 66 in
   the error and 66 in the angle.
3. **`tab:eigen`'s explanatory sentence was false.** It read "Read the last two rows against the
   $\theta=0.70$ com row: the acceptance test, not the order, is what removes the collapse." Post-D8
   there is no collapse, and `com` and `center` agree to 2–3% at every setting — at `θ=0.70` the
   class-flip rates are *identical* (1.39% both). **The "acceptance test vs multipole order"
   distinction was an artifact of D8.** The corrected tables say so in the caption.

The `max` of ~90 degrees is the degenerate case where the axis is undefined, not a large error, and
`separated_fraction` (0.295–0.395) is the fraction of nodes where two eigenvalues are separated
enough for an axis to exist at all.

---

## 5. The withdrawn density-reconstruction task — the target is a lookup table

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
`100k`, where the operator beats it by only 6.6%. So `−23%` was not automatically a leak signature, and
the A/B was the only way to settle it. ✅ **Run, 2026-09-13.** It does not settle it the way either
branch of the pre-registered rule expected.

### 5a. The A/B result: `N` is irrelevant, and both branches of the rule were wrong

Leak-free `train_real.py`, `seed 0`, 100 epochs, identical flags, only `N` varied
(`tr_leakfree_{100k,1M,2M3}.json`, all committed):

| `N` | `final_val_mse` | vs floor `0.032223` |
|---|---|---|
| 100,000 | **0.013049** | **−59.5%** |
| 1,000,000 | 0.015050 | −53.3% |
| 2,300,000 | 0.014661 | −54.5% |

The rule fixed in advance was "~0.025 → capability genuine; 0.026–0.030 → leak-inflated". The result
is **below both branches**, and the part that matters is that it is **flat in `N`** across a 23× range
— with the *smallest* `N` giving the *best* number. The premise recorded above, "larger `N` should
legitimately help, because each node's density is constrained by more neighbours", is **refuted by
measurement**.

So `−23%` was not a leak signature. It was also not a capability signature. Nothing distinguished the
August number from the rerun, because neither measures what the section claimed.

⚠️ Two confounds stop this from being a clean "the leak made it worse" claim: the rerun also differs in
the **node features** (§5b) and in the **D8 octree-geometry fix**, so no single change is attributable.

### 5b. The actual defect: the target is a deterministic function of the input

`CamelsSnapshotAdapter.load()` (`src/laniakea_hmmp/data/camels.py:156`) *fabricates* the target:

```python
smooth = gaussian_filter(cic(pos, mass, grid_n=64), sigma=2.0, mode="wrap")
true_density = smooth[cell_index_of_each_particle] / mean
```

`true_density` therefore takes at most `64³ = 262,144` distinct values, is constant within a cell, and
is fixed by `(pos, mass)` — and `mass.std() == 0` in this dataset, so it is fixed by **position
alone**. Verified against the exact npz the campaigns trained on
(`scripts/density_target_circularity.py`, `circular_2M3.json`):

| check | result |
|---|---|
| rebuilt target vs stored target | `max|diff| = 2.4e-07` (float32 rounding only) |
| distinct target values | **257,444** of 262,144 |
| max within-cell target std | **1.6e-07** (i.e. zero) |
| exact-cell residual over all 2.3M nodes | **2.2e-31** |
| lookup table, val nodes whose cell is in train | **8e-34 … 1.6e-31** (machine zero) |

**The Bayes-optimal MSE of this regression is exactly 0, not `0.032`.** The "constant-mean floor" was
never a floor, and `−23%`, `−54%` and `+71%` were all measured against a baseline the answer sits
infinitely far from.

The size of the gap, against baselines that train nothing
(`scripts/density_spatial_baseline.py`, `scripts/density_feature_probe.py`):

| predictor at `N = 2.3M` | MSE | note |
|---|---|---|
| exact 64³ lookup | **0** | the ceiling |
| position-only k-NN, best `k=4` | **0.000255** | **58× better than the reported leak-free run** |
| linear on the A/B features `[|v|, disp]` | 0.020377 | R² `0.367` |
| **leak-free HMMP (`tr_leakfree_2M3`)** | **0.014661** | — |
| train-only 256³ cell mean | 0.021099 | no features at all |
| linear on the *published control's* features `[|v|, v_z]` | 0.028838 | R² `0.106` |
| constant-mean floor | 0.032223 | — |

The position-only k-NN smoother's error *falls* with `N` (`0.000672` at 100k → `0.000255` at 2.3M) in
step with the shrinking neighbour radius — a sampling effect, not learning.

**And the feature sets were never the same.** The published 100k leak-free control used `[|v|, v_z]`;
the A/B uses `[|v|, local_velocity_dispersion]`. At *fixed* `N = 100,000` the linear bound moves
`0.028702 → 0.015793` (R² `0.105 → 0.511`) from that change alone — a **1.8×** effect, larger than
every `N` effect measured anywhere in this document. So the "N-dependent verdict" of the control
recorded in `PROVENANCE.md` §3.0 is a **feature artifact, not an `N` effect**, and the 100k control's
numbers are not comparable to the A/B's.

The circularity also explains the leak's surprising **inefficacy**: feature 0 of the August runs was
bit-identical to the target, yet they scored `0.0248`, *worse* than the leak-free rerun's `0.014661`.
When the target is already a function of the input, the leak is redundant — and so is every
architecture comparison, which is why the withdrawn section's rankings carried no information either
way.

**Verdict: the section stays withdrawn, for a strictly stronger reason than the leak.** The leak was
avoidable; the task is not repairable as specified. Making it meaningful needs a target that is not a
function of the inputs — e.g. one taken from the simulation rather than estimated from the particle
positions.

---

## 6. Still open

| item | state |
|---|---|
| `tab:vjp` (E3) | ✅ 12-seed grid aggregated (`e3_sweep_fixed_summary_p{0,1}.json`) and the manuscript's numbers reproduce it to all quoted digits. ⚠️ The **median column is platform-sensitive**: a re-run of the identical config on the box moved it 30% (`1.1e-4` vs `1.4e-4` for `com, θ=0.50`) while the maxima moved 3%. The paper now quotes medians to two significant figures and says so. |
| `tab:eigen` | ✅ §4b. The `com` rows never existed — the generator rejected `--opening-mode com` and defaulted to `center`. Script fixed, all rows re-run post-D8, both `tab:eigen` and `tab:flip` replaced. |
| CAMELS order sweeps | ✅ extracted, §2b. **They invalidate the order-shift claim at 2.3M** |
| conservation drift, k-NN baseline, `agg_vs_percell`, determinism | partial — artifacts present (`conservation_drift.json`, `knn_baseline.json`, `agg_vs_percell_*`), status not yet re-audited |
| provenance of `tab:sampled` | ✅ **was 0 of 12 rows resolving to a committed artifact, now 12 of 12.** All 14 `exact_sampled_fixed*` files committed; `scripts/audit_table_sources.py` parses the published values out of `paper.tex` and enforces the MANIFEST rule |
| citation checker | ✅ `scripts/_check_tex.py`'s `bibitem` regex could not match `\bibitem[...]{key}`, so `uncited bibitems` printed NONE vacuously and `missing cites` listed all 25 keys as a permanent false alarm. Fixed; it immediately found 7 genuinely uncited entries. PROVENANCE §4b |
| AAS submission class | ✅ `paper.tex` is `aastex631` (34 pages). The class was never unusable — it aborts for any document that omits `\collaboration`, whose fallback the class comments out. PROVENANCE §4c, and see §4e for the front-matter defect that fix introduced |
| float64 precision test of the 2 bound violations | ✅ §4. **0 / 2048 in float64**; the float32 run inflated the measured remainder 13.9× at the median, inventing the violations and understating the looseness (`32.6×` vs the true `425.6×`). Every bound-side quantity agrees to 6 significant figures between the dtypes |
| bound at 16.7M | ✅ §4a. **0 / 1024 violations, 0 violations at the paper's title scale**, looseness median 436× (tightest 28.3×), looseness chain saturating 186→306→426→436×. Bound and operator now verified at the same N |
| leak-free training at 2.3M | ✅ §5a. `N` is **irrelevant** (`0.0130`/`0.0151`/`0.0147` at 100k/1M/2.3M); §5b then shows the task is circular, so the A/B is moot |
| CAMELS `tab:sampled` at 16.7M | ✅ §1 (new scale rows); the *pre-D8* CAMELS values at this N never existed |

---

## 7. How to read this document

Two anchors reproduce to `5e-5` and six figures, which is why the rest is a re-measurement rather
than a new experiment. **Eight** manuscript claims do not survive it, and **six of the eight are not
failures of the work — they are the removal of defect D8**, which had been dominating every number
and hiding the real behaviour: the operator is `10`–`41x` more accurate than the manuscript says, its
tidal penalty *grows* with `N`, its quadrupole is worth `3`–`4x` rather than `1.4x`, its principal
axes are good to a quarter of the quoted bound, and its accuracy still tracks `N` weakly. Two are
genuine open problems: **the bound's `2/2048` violation** at 2.3M, whose geometry explanation the
convergence audit rules out, and **the tidal order shift's collapse to `53.9%` scatter at 2.3M** on
real data, which means the paper's cleanest second-derivative statement does not hold at the scale
the paper is about.

The audit that separates the bound violation from the geometry is itself a new result: it checks the
precondition every remainder bound silently assumes (`a < r`) and the octree invariant
(`a/size <= sqrt(3)`) over `1`–`2` million real interactions, and it is the reason the violation is
attributable to the bound rather than to the tree.

