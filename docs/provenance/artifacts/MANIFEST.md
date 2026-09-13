# Curated artifacts: the source for every number the manuscript quotes

**Rule this directory exists to enforce: a number quoted in `paper.tex` must have its artifact in
this directory.** A figure whose artifact is not in the repository is indistinguishable from an
invented figure, and that is not a hypothetical here — it has already cost one wrong commit.

## Why this exists

`outputs/` is gitignored, because most of what lands there is scratch: training curves, sweep
intermediates, probe runs. The consequence went unnoticed until 2026-09-13, when a revision of
Appendix D1b declared the leak-free control's numbers (`GT 0.025726` vs `HMMP 0.027378`)
**unsourced** after a search of every `outputs/*.json` in the repository found none of them. The
search was correct and the conclusion was wrong: the artifact existed, it was simply never
committed. The same was true of every E1/E2/E4 artifact the manuscript cites.

So: `outputs/` stays scratch, and the subset the paper depends on is copied here and committed.

## What is here, by manuscript claim

| Manuscript claim | Artifact |
|---|---|
| Sampled-query validation of the complete operator, force **and** Jacobian, at 2.3M | `exact_sampled_*`, `e4_seed*` |
| The **16.7M** rows of `tab:sampled` — the paper's *title* claim | `exact_sampled_fixed_n16777216_q{1024,2048}.json`, `exact_sampled_fixed_quad_n16777216_q{1024,2048}.json`, `seedscan_n16777216_q1024_p{0,1}_qs{1,2,3}.json` |
| Eigenvalue error, principal-axis misalignment, class-flip rate | `e2_eigen_*` |
| Acceptance-criterion comparison (centre of mass vs geometric centre vs circumsphere) | `e1_camels_*` |
| Multipole-order shift, force and tidal, on real CAMELS data | `order_sweep_tidal_camels_*` |
| Multipole-order shift on controlled synthetic clouds | `multipole_order_sweep*`, `order_sweep_tidal_synth*` |
| Aggregation-level check of the order-shift measurement | `agg_vs_percell_*` |
| Exact-N-body agreement (the post-D8 anchor, rel `0.001996`) | `exact_nbody_fixed.json` |
| Cell-geometry constant (defect D8's payoff) | `cell_geometry_constant.json` |
| Conservation drift, k-NN cutoff baseline, cost scaling | `conservation_drift.json`, `knn_baseline.json`, `scaling.json` |
| The withdrawn density-reconstruction control (D1 / D1b) | `probe_legit_100k.json`, `probe_modern_100k.json`, `baseline_matched_100000_seed*.json` |
| **Why the density section is withdrawn** — the target is a deterministic function of the input | `circular_2M3.json`, `spatialprobe_2M3.json`, `featprobe_2M3.json`, `tr_leakfree_100k.json`, `tr_leakfree_1M.json`, `tr_leakfree_2M3.json` |

## What is deliberately NOT here

* Training and reconstruction artifacts (`tr_*`, `dist_*`, `baseline_*_1M*`, checkpoints, figures).
  That work is withdrawn and re-committing its outputs would re-anchor a retracted claim.
  **One carve-out:** the six files in the "why the density section is withdrawn" row above are kept
  because they are the *evidence for the withdrawal* (`PROVENANCE.md` §3.0b), not sources for any live
  number. They document a defect, and a defect whose artifact is missing is the exact failure this
  directory exists to prevent.
* Plots. They are regenerable from the JSON.
* Anything produced by the pre-D8 tree. The D8 defect changed the octree, so pre-D8 artifacts are
  historical evidence for the defect, not sources for current numbers; where they matter they are
  named in `PROVENANCE.md` with their values.

## Provenance of the copies

Copied 2026-09-13 from the working `outputs/` of the local checkout. The GPU instances hold their own
copies of the same artifacts, and **four were cross-checked by SHA-256 against the no-GPU instance's
`/root/autodl-tmp/outputs/` and matched byte-for-byte**:

| artifact | SHA-256 (first 16) | box | local |
|---|---|---|---|
| `e2_eigen_camels_n100000_center.json` | `a48f55cf61fd2c08` | match | match |
| `e1_camels_n100000_center_bigtheta.json` | `492dd4d4126e1c7a` | match | match |
| `agg_vs_percell_camels_n100000.json` | `df72bc610903f1a8` | match | match |
| `order_sweep_tidal_camels_n1000000_q2048_leaf8.json` | `c0bb9a93a6c6b01c` | match | match |

`probe_legit_100k.json` and the five `baseline_matched_100000_seed*.json` were fetched from that same
instance because they existed only there; they are what resolved the D1b incident.

The six density-task evidence files (`circular_2M3.json`, `spatialprobe_2M3.json`,
`featprobe_2M3.json`, `tr_leakfree_{100k,1M,2M3}.json`) were produced on the 4×A800 instance on
2026-09-13 by `scripts/density_target_circularity.py`, `scripts/density_spatial_baseline.py`,
`scripts/density_feature_probe.py` and `scripts/train_real.py`. Their exact invocations are recorded
in `POSTD8_RECONCILIATION.md` §5a–5b.

**The 16.7M set was recovered the same way, and it is the reason this directory exists.** The paper's
title asserts validation at 16.7M particles and `tab:sampled` prints two rows at that scale, but a
search of this directory found **no artifact at that N** — the files were sitting in the GPU
instance's `outputs/`, uncommitted, exactly as `probe_legit_100k.json` had been during the D1b
incident. They are now here and they reproduce the published rows to every printed digit:
`p=0, Q=1024` → force `0.001613` / tidal `0.017358` / `T/F 10.76`; `p=1, Q=1024` → `0.000588` /
`0.009400` / `15.97`. The `Q=2048` runs and the three per-query-seed runs are committed alongside
because the caption's "factor 1.7 and 2.0 over a 1678× range" and its sampling-uncertainty statement
are drawn from them.

*This is the third time a headline number has been found to have no committed source. The pattern is
always the same: `outputs/` is gitignored, so a number can be entirely real and still impossible to
check. The fix is never to re-word the claim.*

**`scaling.json` exists only in this directory** — it is absent from the no-GPU instance — so for that
one the committed copy is the sole surviving artifact. That is the argument for this directory in one
line.

Generation scripts and their exact invocations are in `PROVENANCE.md`. Where a number in the table
above was produced by a script whose invocation is recorded in a `*_batch.sh` or `rerun_*.sh` on the
GPU box, that script is in `scripts/`, and the artifact's `.log` sibling (where one exists) carries the
stdout record.

## Maintenance

New paper numbers: copy their artifact here in the same commit that quotes them. If an artifact is
too large to commit, say so explicitly at the point of citation rather than leaving the reader unable
to check — an unstated gap is the failure mode this directory was created to close.
