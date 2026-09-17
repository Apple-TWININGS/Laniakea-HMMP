# GPU re-measurement checklist (post-D8)

*Written 2026-09-13. Purpose: everything that must be re-measured on the GPU box because defect D8
changed the octree, plus the one measurement this session added that has no CPU equivalent.*

Read beside `SALVAGE_2M3.md` (what the defects invalidated) and `PROVENANCE.md` (artifact → script).

---

## Where this stands (resume here)

**Paper.** `paper.tex` is the AAS Journals version — AASTeX `aastex631`, `\submitjournal{ApJS}`,
`\input`ing the shared `appendices.tex` — and it compiles with `tectonic 0.17.0` at exit 0, **34
pages**, no undefined references or citations. `paper_icml.tex` is *derived* from it by
`scripts/make_icml_version.py` and is kept as a format only (29 pages), not as a submission. Its
centrepiece is the proven second-derivative error law (`app:secondorder`), with the
mean-is-not-a-bound measurement (`sec:meanisnotbound`), the criteria and their two safety lines
(`sec:criteria`), the failed self-certification record (`sec:selfcertify`), the adjoint-error results
(`sec:vjp`), the D8 case study and the cost profile.

**Objective status.**
| # | Item | State |
|---|---|---|
| (1) | Provable second-derivative bound, exact constants, geometry dependence | done |
| (2) | Single-cell scaling law | done |
| (2) | **2.3M sampled validation of the bound** | **DONE**, and at 16.7M — zero violations over 13,312 sampled nodes |
| (3) | Mean is not a bound | done |
| (4) | Differentiability + adjoint error + JZ-FMM reconciliation | done |
| (5) | Single-paper reformat | done |

**Two blockers recorded here on 2026-09-13, both since resolved.** They are kept (struck through)
because the first one explains why the front matter looks the way it does.

1. ~~ApJS requires the AAS class and this TeX distribution's `aastex631`/`aastex63` are broken — both
   abort at `\maketitle` even for a minimal document.~~ **RESOLVED.** The class is not broken. The
   failure is a front-matter ordering problem: the front matter must sit *inside* the document
   environment, and `\maketitle` must not be used — the AASTeX v6.3.1 Author Guide never mentions it.
   `paper.tex` now builds with `aastex631` at exit 0 and 34 pages.
2. ~~`h5py` is absent from the local venv, so the CAMELS adapter test is the one test excluded from
   local runs.~~ **RESOLVED.** `h5py` and `hdf5plugin` are installed; the suite is **85 passed**.
   (`data_cache/camels_2M3.npz` is also absent locally but is present on the A800 box — see §5.3.)

**Target box: AutoDL, A800 x 4.** The paper's memory claim was measured on one 80 GB device, so the
A800-80GB profile is the right one; see §5 for first steps on that machine.

---

## 0. What does NOT need re-running

Stated first so the GPU time is not spent twice. These depend only on analytic or synthetic inputs and
were produced or re-verified after D8, on CPU:

| Result | Where | Why it is safe |
|---|---|---|
| Second-derivative error law: `mu_l`, `Lambda_l` | `outputs/hessian_constant.log` | Analytic, verified against finite differences of solid harmonics; no tree involved |
| Per-interaction bound and its looseness | `outputs/error_law_bound.json` | Single synthetic cells, no tree |
| Single-cell surplus (works) and both operator-level surplus failures | `outputs/selfcertify_*.json` | Synthetic clouds, built from the post-D8 tree |
| Order-general far field verification | `scripts/_diag_any_order.py` | Synthetic, CPU, run after D8 |
| Mean-vs-worst second-derivative statistics | `outputs/r1_hessian_error_structure.json`, `outputs/e2_eigen_*` | Synthetic cloud; **re-read, not re-run** — but see §2 item 6, the CAMELS `e2` files DO move |
| Criterion safety lines (`1/sqrt3`, `2/sqrt3`) | `paper.tex` `sec:criteria` | Algebra |

---

## 1. One-command entry points

The repository already batches most of this:

```bash
bash scripts/rerun_sampled_validation.sh     # the N-ladder sampled validation (65 s reported)
bash scripts/rerun_sweeps_logged.sh          # the order/theta sweeps, logged
bash scripts/check_gpu_determinism.sh        # the determinism claim, which was WITHDRAWN
```

Run those first, then work §2 for the items they do not cover. Every run should be logged; the
repository's convention is that a number without a log is not a number.

---

## 2. Itemised: artifact → command → what to check

**1. Exact N-body agreement (synthetic).** `scripts/exact_nbody.py --opening-mode com`
→ `outputs/exact_nbody_fixed.json`. Known post-D8 anchor: global relative error `0.001996`, cosine
`0.999998` at `N=2000`, `theta=0.5`, `eps=1e-4`. Pre-D8 the same run gave `0.021419`, i.e. D8 bought
`10.7x`. **If this does not land near `0.001996`, D8 is not fixed in the tree you are running and
nothing below is meaningful.**

**2. Sampled-query validation to 2.3M.** `scripts/exact_nbody_sampled.py` →
`docs/provenance/sampled_validation/*`. This is the paper's scale claim. Re-run the whole N ladder;
the query-sampling error bars (`outputs/e4_seed*`) must be regenerated with it.

**3. Multipole-order sweep, force.** `scripts/sweep_multipole_order.py` →
`outputs/multipole_order_sweep.json`. **Note this artifact was never committed**; the author has said
a copy may be on another machine. Re-running produces it. Known post-D8 anchor on controlled synthetic
clouds: the product `ratio * theta = 2.374879 +- 0.117030` (scatter `4.93%`); pre-D8 it was `1.171830`.
The paper's `tab:ordersweep` must be updated from the new run.

**4. Multipole-order sweep, tidal.** `scripts/sweep_multipole_order_tidal.py` →
`outputs/multipole_order_sweep_tidal.json`. Post-D8 anchor: tidal product `1.774`, scatter `2.9%`.

**5. The same two sweeps on real CAMELS data.** `scripts/sweep_multipole_order_tidal_camels.py` →
`outputs/order_sweep_tidal_camels_*`. These are where the product is NOT constant, which is a paper
claim, so they must be re-measured rather than assumed. (**Done 2026-09-17**: the pre-D8 drift of
`2.2x` is now `1.6`--`1.9x` across the three scales, and the tidal product's scatter grows with `N`
to `53.9%` at `2.3M`, where it is no longer resolvable. Artifacts
`docs/provenance/artifacts/order_sweep_tidal_camels_n*_postd8.json`; the paper quotes them in
Table 11.)

**6. Eigenvalue / class-flip metrics.** `scripts/eval_tidal_eigenmetrics.py` →
`outputs/e2_eigen_*`. **The CAMELS `e2` files move; the synthetic ones do not.** `paper.tex`
`sec:physics` reports the class-flip rate `5`--`7%` and the `6 deg` worst-case principal-axis error
from these.

**7. The acceptance-criterion comparison.** `scripts/eval_tidal_eigenmetrics.py` plus the E1 artifacts
`outputs/e1_camels_n100000_*`. Appendix `app:scenes` and `app:surface` rest on these; the `theta=1.20`
onset and the `5`--`7%` flip rate both need re-measuring.

**8. Gradient / VJP error (E3).** `scripts/eval_vjp_error.py` →
`outputs/e3_sweep/*`, summarised by `scripts/summarize_e3.py`. The paper's `tab:vjp` numbers
(amplification max `0.775`, zero failures, `cos >= 0.99999`) are synthetic so they do not move, but the
`--opening-mode` requirement and the order-matched denominator fix should be re-confirmed on the box.

**9. Conservation drift and the k-NN baseline.**
`scripts/eval_conservation_drift.py` → `outputs/conservation_drift.json`;
`scripts/eval_knn_baseline.py` → `outputs/knn_baseline.json`.

**10. Forward-pass time scaling.** `outputs/scaling.json`. Indicative, already scoped as such.

**11. Peak memory to 2.3M — the one number with NO CPU fallback.**
`scripts/benchmark_memory.py` → `outputs/memory_hmmp_2M3_capped.json`,
`..._uncapped.json`. `benchmark_memory.py:91` returns `float("nan")` when no CUDA device is present,
so this is the only headline number that cannot be checked anywhere but the box. Three things to
carry into the re-run, from `SALVAGE_2M3.md` §3:
   * `max_interactions` is an **accuracy** knob, not only a memory knob — the descent breaks out of
     the tree once the cap is reached, and dropped interactions are not recovered, so the capped and
     uncapped rows are two different operators. Label any number with the cap it used.
   * `iter_interaction_batches` is **dead code whose docstring claims to bound peak memory**; it
     materialises the full list before slicing. Do not wire it in without fixing it first.
   * `measure()` does call `reset_peak_memory_stats()` per run, so the per-N peaks are not a running
     maximum. That part is sound.

**12. Determinism.** `scripts/check_gpu_determinism.sh`. The claim was withdrawn; if it is to be
restored it needs a fresh run, not a re-reading.

---

## 3. NEW: the second-derivative bound at 2.3M (this session's gap)

The law is verified per interaction on single cells and the order surplus was run on a real tree at
`N=1200`. **Neither is the 2.3M sampled validation the objective asks for.** To close it:

* extend `scripts/error_law_bound.py` (or add a sibling) to accept a tree plus a query sample, so the
  bound is evaluated on the *actual* admitted cells of a `2.3M` tree rather than on synthetic cells;
* for each sampled query node report the bound, the measured exact remainder from
  `scripts/exact_nbody_sampled.py`, and the ratio — the deliverable being **"the bound holds at 2.3M
  and is loose by a factor of X"**, which is a much stronger statement than the single-cell result;
* expect the ratio to be worse than the single-cell `11`--`48x`, because the real cell population
  includes flatter and more asymmetric cells than the synthetic sweep. **Report whatever it is**; if
  the bound is violated at scale, that is a defect in the constants and must be recorded, not smoothed.

This is the last item standing between the current manuscript and objective item (2).

---

## 4. After the runs

1. Update the affected tables in `paper.tex`: `tab:ordersweep`, `tab:sampled`, `tab:eigen`,
   `tab:vjp`, the cost tables, and the memory claim in the abstract and title clause.
2. Update `PROVENANCE.md` with the new artifact values, keeping the pre-D8 values beside them — the
   before/after pairs are evidence for D8, not clutter.
3. Update `README.md` for the same numbers.
4. If a re-measured number contradicts a paper claim, the claim changes, not the number. That has
   happened three times in this repository (D2, D6, D8) and it is the reason the disclosed-defect
   appendix exists.

---

## 5. First steps on AutoDL (A800 x 4)

**5.1 Get the repository there.** It is private, so either
`gh auth login && gh repo clone Apple-TWININGS/Laniakea-HMMP`, or copy the folder over. Nothing below
needs the local machine.

**5.2 Environment.** `requires-python >= 3.10`; the AutoDL images ship a CUDA torch, so do not
reinstall it blindly:

```bash
python -m pip install -e ".[dev]"        # numpy, torch, scipy, h5py, pytest
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"   # want True 4
```

**h5py is not optional here and it is missing from the CPU-side venv used for the rest of this work**
(which is why `tests/test_camels_adapter.py` is the one test excluded from the local run). Without it
the CAMELS adapter cannot even be imported.

**5.3 Data.** `data_cache/` is gitignored and on the local machine it holds only the four Lumyn scene
files and two synthetic clouds — **`camels_2M3.npz` does not exist locally**. **It does exist on the
A800 box, along with the other simulation snapshots**, so no extraction is needed there: check
`data_cache/` (or wherever the snapshots were left) first and point `--npz` at what is there. Only if
a file is genuinely missing is this a blocker:

```bash
python scripts/make_synthetic_npz.py --n 200000 --grid-n 128 --out data_cache/synthetic_n200000.npz
python scripts/extract_2m3.py                       # only needed if camels_2M3.npz is absent
```

If the CAMELS L25n256 snapshot itself is unavailable, the CAMELS half is **blocked rather than
substitutable**, because the paper's `2.3M` claim is about CAMELS specifically. The synthetic half can
always proceed.

**5.4 Do the anchor check before anything else.** Run §2 item 1 and confirm the synthetic exact
N-body error lands near `0.001996` (pre-D8 was `0.021419`). If it does not, the tree you are running
does not have D8 fixed and no downstream number is worth collecting.

**5.5 Environment conventions the repository's provenance already assumes.** Single-device runs use
`CUDA_VISIBLE_DEVICES=0`; long runs are detached and logged, e.g.

```bash
PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 nohup python scripts/eval_vjp_error.py \
    --npz data_cache/camels_2M3.npz --n 100000 > outputs/e3_camels.log 2>&1 &
```

The full historical pattern is in `docs/provenance/bash_history.txt`. **A number without a log is not
a number** — this repository has been burned by that more than once.

**5.6 Order of work, cheapest first.** `rerun_sampled_validation.sh` (65 s reported) → the two
synthetic order sweeps (`sweep_multipole_order.py`, `sweep_multipole_order_tidal.py`) → the CAMELS
order sweeps → `eval_tidal_eigenmetrics.py` → the `2.3M` sampled ladder → `benchmark_memory.py` last,
since it is the most expensive and the only one whose result can materially strengthen or weaken the
title clause.

**5.7 While those run: build the §3 script.** The `2.3M` sampled test of the *second-derivative bound*
does not exist yet. It is the last item between the current manuscript and objective item (2), and it
is pure CPU-side code that can be written while the GPU is busy.

