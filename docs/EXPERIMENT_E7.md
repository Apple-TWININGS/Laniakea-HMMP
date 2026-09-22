# EXPERIMENT E7 — controlled-geometry single-cell experiment

**Status: RUN, and finished on 2026-09-22.** Written by the handoff session, 2026-09-12; run on
2026-09-14 (`scripts/probe_cell_geometry_constant.py`, sections 1-5) and closed on 2026-09-22 by the
holdout that section 5 needed (`scripts/e7_holdout_bound.py`).

**Result, in one line.** `K` is bounded above (`K_tidal_max` 59.6) so the one-order inequality holds
with `C = 1/min K`, **but the constant does not survive a geometry holdout**: calibrated on nine cell
geometries and tested on the tenth, the spherical shell violates it at 13 of 90 samples and forces `C`
up 2.34x (tidal) and 4.38x (force), while a fresh *seed* transfers with zero violations. The binding
case is the near-degenerate spherical shell, where the octupole is weakest. The paper reports the
scaling law per dataset and the constant per family of cell geometries; see Appendix `app:percell`
and `docs/PROVENANCE.md` "E7 finished".

**What this file still is:** the specification, kept because the pre-registered criteria are what make
the result interpretable. Note that the header above was stale for eight days after the experiment ran
-- `docs/README.md`'s index quotes documents' own self-reported status, so a stale self-report
propagates. Original header follows.

**Original status:** specification only, not yet run. Written by the handoff session, 2026-09-12.
**Owner:** next agent. **Priority:** highest of the remaining experiments (E1–E8), because it is
the only one that can turn the paper's weakest claim into a positive result.

---

## 1. The question, stated precisely

The aggregate measurement (`scripts/diagnose_aggregate_vs_percell.py`) showed that the fitted
constant drifts by ×1.30 at the per-interaction level and ×1.65 at the aggregate level across
conditions. But **every quantity that script can measure is a weighted average over the
distribution of admitted cells**, whereas a bound's constant is a statement about *one cell's
geometry*. So the aggregate measurement cannot decide the question.

**Do not ask "is the measured constant constant?"** The answer is no, and that is uninteresting.
Ask this instead:

> Across all cell geometries, does the measured per-interaction quantity
> `K = (ε_0 / ε_1) · (R/r)`
> have a **finite and stable supremum**?

* A universal *upper bound* may hold even when measured constants vary, because a bound is
  allowed to be loose. What matters is whether the quantity is **bounded above**, not whether it
  is constant.
* **If the sup is finite and stable** → there exists a universal constant for the
  second-derivative remainder, and we can state a real bound with an empirically calibrated
  constant. Route B delivers.
* **If it diverges** (some geometry makes it arbitrarily large) → no uniform constant exists; the
  bound must carry a shape-dependent term, and we report the scaling law plus that term. This is
  also a publishable result, and it is the honest one.

Both outcomes are results. The experiment is decisive either way, which is why it is worth doing
before any more paper edits.

---

## 2. Setup — one source cell, one query particle

Take a single cubic source cell of side `R` centred at the origin, containing `n` particles at
positions `y_j` with masses `m_j`. Put the query particle at `x = r·ê_x` (fixed direction `+x`).

Require **well-separatedness** so the query is unambiguously outside the cell:

```
r > (1/2)·√3·R        (the query lies outside the cell's circumscribed sphere)
```

Compute, using the **already-validated** library paths (do not re-derive anything — that is how
R5 happened):

| Quantity | How |
|---|---|
| exact force and tidal at `x` | `src/laniakea_hmmp/models/exact_field.py` |
| monopole (p=0) force and tidal | `HMMPLayer.far_field_acceleration_and_tidal` with a one-cell interaction list, `use_quadrupole=False` |
| monopole+quadrupole (p=1) | same, `use_quadrupole=True` |

Then

```
ε_p^force = |a_p - a_exact| / |a_exact|
ε_p^tidal = ||T_p - T_exact||_F / ||T_exact||_F
K(ρ)      = (ε_0 / ε_1) · ρ ,      where ρ = R / r
```

The prediction to test is `ε_0/ε_1 ∝ r/R`, i.e. `K` should be roughly independent of `ρ` — the
single-cell analogue of the `ratio·θ = const` result already established by
`scripts/sweep_multipole_order_tidal.py`. **First reproduce that ρ-independence**, then ask what
`K` depends on.

---

## 3. Configurations (all defined on the unit cube, then scaled by `R`)

| ID | Geometry | What it probes |
|---|---|---|
| G1 | single particle at the cell centre | degenerate: `ε_1 = 0`; a sanity anchor |
| G2 | two particles symmetric about the centre, `±d` on x | the exact increment identity `Δa = −6md²/R⁴` already pinned by tests |
| G3 | `n` particles evenly spaced on a line through the centre | maximally anisotropic, dipole-free |
| G4 | equilateral triangle in a plane through the centre | planar |
| G5 | uniform random inside the cube | the "typical" case |
| G6 | two tight sub-clusters at opposite corners | strongly bimodal |
| G7 | all `n` on a spherical shell | isotropic |
| G8 | one heavy central particle + a light uniform halo | **mass contrast** |

`G2` and `G3` are the important ones: they are where the multipole expansion is least
"typical", so if `K` is going to blow up anywhere, it will be there.

---

## 4. Required invariances (these must hold; if one fails, suspect a bug before a discovery)

Check each — they are cheap and they are how the *next* R5 gets caught early:

1. **Scale invariance.** Scale `R` and `r` together by ×10, ×100. `K` must not change.
   (If it does, `K` is not the dimensionless quantity we think it is.)
2. **Particle-count invariance.** Double `n` with the same normalised layout (e.g. subdivide each
   particle into two half-mass neighbours). `K` must not change.
3. **Mass-scale invariance.** Multiply every `m_j` by 10. `K` must not change.
4. **Direction invariance.** Rotate the whole configuration (cell + query) rigidly. `K` must not
   change. This one is a strong check on the ticklish quadrupole algebra.
5. **Tracelessness.** Every computed tidal tensor must be traceless to machine precision. This is
   the invariant that caught R5; keep it as a permanent assertion.

---

## 5. The decisive comparison

For each geometry, sweep `ρ = R/r ∈ [0.15, 0.60]` (stay below `1/√3 ≈ 0.577`, the Salmon & Warren
threshold) with several samples/directions, then:

* **Plot `K(ρ)` per geometry.** Establish that it is roughly flat in `ρ` (else the `∝ 1/ρ` law
  itself fails at the single-cell level, which would be a bigger finding — report it).
* **Take `K_max = max over geometries and ρ` and its scatter.** This is the candidate universal
  constant.
* **Report how `K` varies *within* a geometry family** (different random seeds for G5, G6) versus
  *between* families. This is the number that decides the question.

**Report, for the force and for the tidal tensor separately.** The whole point is the second
derivative, so the tidal column is the headline.

---

## 6. The bridge back to the aggregate drift

E7 alone is a single-cell statement. To connect it to the observed aggregate drift:

1. Take a real snapshot, build the tree, and collect the **actual admitted cells** for a query set.
2. For each admitted cell, compute its normalised geometry (e.g. the eigenvalue ratios of its
   `D = Σ m (y−com)(y−com)ᵀ`, plus `ρ`).
3. Compute `K` per cell using the machinery from §2.
4. Check whether the **distribution-weighted average of the per-cell `K`** reproduces the
   aggregate constant measured directly.
   * If yes → the aggregate drift is fully explained as a mixture of geometries, and the
     single-cell `K` is the fundamental object. This makes §5's `K_max` a meaningful universal
     constant.
   * If no → something outside cell geometry is contributing (interaction-list effects, the
     near/far split, coherent cancellation across cells), and that becomes the paper's
     characterised limitation rather than an unexamined caveat.

This step is what converts E7 from a toy into evidence about the real operator.

---

## 7. Pitfalls to avoid (each one has already bitten this project once)

1. **Expand a cell to ALL descendant particles, not just leaf children.** `expand_leaf_particles`
   is only correct for leaf cells; using it on an internal node silently drops entire subtrees.
   This is exactly the bug that invalidated `scripts/diagnose_farfield_scaling.py` (HANDOFF §2 R2).
2. **The tidal tensor must be the Jacobian of the force**, `3 d dᵀ/r⁵ − I/r³`, not `3 d dᵀ/r² − I/r³`.
   Assert tracelessness (HANDOFF §2 R5).
3. **Do not use absolute-norm ratios as the headline metric.** 20 nodes out of 32,000 carry 95.4%
   of the absolute tidal error under the centre-of-mass criterion, so the norm ratio is
   outlier-dominated. Use per-node relative errors, and report medians alongside means.
4. **Calibrate before believing.** Reproduce a number you already trust (`ratio·θ = 1.171843` for
   the force on the published grid) inside the new script before trusting any new output.
5. **Check the invariant, not just the magnitude.** A plausible-looking number fooled four rounds
   of revision; tracelessness is exact and cannot be fooled.

---

## 8. Deliverables

* `scripts/probe_cell_geometry_constant.py` — the single-cell experiment (§2, §3, §4).
* `scripts/bridge_aggregate_constant.py` — the real-snapshot bridge (§6), if it can be done.
* `outputs/cell_geometry_constant.json` — raw numbers, per geometry per `ρ`.
* A short section for the paper, phrased for **whichever** outcome occurs (§1). Do not pre-commit
  to the positive outcome in the prose.
* If §5's `K_max` turns out finite and stable, the paper's contribution (ii) changes from
  "the remainder is left open" to "the second-derivative remainder's constant, measured" — that
  is the only edit to `paper.tex` this experiment authorises, and it must be made **after** the
  numbers exist, never before.
