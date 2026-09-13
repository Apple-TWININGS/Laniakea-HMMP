# D2 — is there a practical failure boundary for the acceptance criterion?

*Run 2026-09-13, post-D8. Artifacts: `outputs/d2_scene_threshold_sweep.json`,
`outputs/d2_mass_concentration_threshold.json`. Scripts:
`scripts/d2_scene_threshold_sweep.py`, `scripts/d2_mass_concentration_threshold.py`.*

## Why this was run

The θ=0.70 collapse that earlier drafts reported was defect D8, not a property of Barnes–Hut, and
with the octree geometry corrected the random lognormal clouds this project had been using show no
collapse at all. But random clouds are *easy* configurations: a centre-of-mass acceptance test needs
a cell whose mass is poorly separated from the query particle, and that is a property of the scene.

Proposed new direction **D2** was therefore: re-measure the onset on dynamically hard scenes
(Lumyn's physical presets — deep unequal wells, close encounters) and see whether the safety
threshold moves down into the range production codes actually use.

## What was measured

Five scenes × eight θ ∈ {0.3 … 1.2} × three criteria × three query seeds, against the brute-force
exact reference at 256 sampled query nodes. Scenes: a lognormal cloud plus Lumyn's `binary_star`,
`globular_cluster`, `spiral_galaxy`, `galaxy_collision`.

**Result 1 — the published criterion is safe across the whole production range.**

| scene | mass share in heaviest particle | `com` onset | `center` onset | `surface` onset |
|---|---|---|---|---|
| synthetic lognormal | ~0 | none ≤ 1.20 | none ≤ 1.20 | none ≤ 1.20 |
| `galaxy_collision` | 7.1% | none ≤ 1.20 | none ≤ 1.20 | none ≤ 1.20 |
| `spiral_galaxy` | 13.6% | none ≤ 1.20 | **1.20** | none ≤ 1.20 |
| `binary_star` | 30.1% | none ≤ 1.20 | **1.20** | none ≤ 1.20 |
| `globular_cluster` | 45.5% | **0.90** | none ≤ 1.20 | none ≤ 1.20 |

Nothing in the published `com` criterion fails at **θ ≤ 0.80** on any scene. Production tree codes
default to θ ≈ 0.7 (GADGET-2/3/4, SWIFT, AREPO, PIKDGRAV3, ChaNGa; all of them COM-anchored, and
several use a relative force-accuracy criterion instead of a fixed θ at all). **At the settings
people run, there is no failure to report.**

**Result 2 — the geometric-centre variant fails at θ = 1.2, exactly where theory says it should.**

`center` (distance to the geometric cell centre) breaks on `binary_star` (tidal error 5.2, cosine
−0.013) and `spiral_galaxy` (cosine −0.023) at θ = 1.2, while `com` does not. This is the analytically
predicted line: for a geometric-centre test the minimum separation between the query particle and an
admitted cell's *expansion* centre is `size·(1/θ − √3/2)`, which **vanishes at θ = 2/√3 ≈ 1.155**.
Above that, admission no longer implies the particle is outside the source's bounding sphere. The
`com` test has no such line — admission implies `r > size/θ`, so for θ < 1 the particle is strictly
outside.

So the geometric-centre criterion does have a real, scene-dependent failure boundary near 1.155,
and it is a genuinely worse criterion than the published one. **But no production code uses a
geometric-centre acceptance test**, so this bounds a hypothetical rather than a practice. It is
worth one appendix paragraph, not a contribution.

**Result 3 — `surface` is safe and most accurate everywhere.** At every scene and every θ up to 1.2
the circumsphere test's cosine stays ≥ 0.99998 and its error is 3–10× below `com`'s. If a user wants
margin at large θ, that is where to buy it.

## The one anomaly — traced, and it is not a failure

`globular_cluster` under the published `com` criterion showed a sharp, seed-dependent jump between
θ=0.80 and 0.90:

| θ | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| 0.80 | 4.69e-3 / 0.99999 | 2.40e-3 / 1.00000 | 4.50e-3 / 0.99999 |
| **0.90** | 1.23e-2 / **0.99992** | 3.66e-1 / **0.93075** | 4.67e-1 / **0.88411** |

Only the query sample varies — same particles, same tree. That looked like the intermittent failure
the earlier drafts had claimed, so it was traced (`scripts/_d2_trace_globular.py`, seed 2).

**It is not a criterion failure, and it is not intermittent physics.** Two measurements settle it:

1. **The error is not concentrated.** At θ=0.90 the worst single node carries 5.3% of the total
   per-node error and the worst five carry 21.3%; the per-node *median* moves smoothly across the
   onset (2.74e-2 at θ=0.85 → 3.36e-2 at θ=0.90). A genuine blow-up would be one node dominating, as
   the D8 artifact was.
2. **The admitted cells are legitimate.** For the worst nodes the closest admitted cell has
   `|com − x| = 0.454` against `size = 0.395`, i.e. `size/dist = 0.871 < 0.90` — admitted by design,
   and the query particle is **outside** the cell (`contains query? False`). The COM test's guarantee
   is only `dist > size/θ = 0.439`, which holds.

The cell's circumsphere radius is `0.395·√3/2 = 0.342`, so the particle sits just **0.11 radii**
outside the source. The monopole error at that separation is `O(size/dist) ≈ 0.87` — the far field is
simply being used where it is a poor approximation. That is what θ=0.90 *means* for a monopole
expansion, not a defect.

The seed dependence is then a **measurement artifact**, and a methodological one worth recording: the
global direction cosine over `Q = 256` sampled nodes is a fragile statistic — whether the sample
happens to include nodes in the near/far transition region swings it from 0.99992 to 0.884, while the
per-node median error barely moves. The query-sampling study (E4) quotes 1.2–1.7% on the *mean
relative error*; the cosine is far more sensitive than that, and should not be quoted from a small
sample.

## Verdict

- **The practical failure-mode line stays dead.** Nothing fails at the θ production codes use, on any
  scene tested, with the published criterion. D2 does not resurrect a contribution, and the one
  anomaly it produced resolves into expected approximation behaviour plus a sampling artifact.
- **What it produces instead** is a clean, theory-confirming negative: the geometric-centre
  criterion's boundary sits at θ ≈ 1.155 as predicted, the COM criterion has no such boundary, and
  `surface` is the safest and most accurate at large θ. That is an appendix table and a sentence, and
  that is the correct scope for it.
- **One methodological by-product is worth keeping**: the global direction cosine is not a robust
  statistic at `Q = 256`. Report the per-node mean or median, which is also what
  Section~\ref{sec:limits} already argues for the tidal tensor.

