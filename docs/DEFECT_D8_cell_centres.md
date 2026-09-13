# Defect D8: the octree's recorded cell centres are offset by a full cell side

**Status: confirmed, reproduced, root-caused, and FIXED in the default path.**
`barnes_hut.py` now steps to an octant centre by `sz / 4.0`; `legacy_geometry=True` restores the
defect for comparison, and the flag is what the before/after numbers below were measured with.

This file is a *working record written while the defect was open*, so its present tense is the tense
of that moment. The authoritative account is the paper's D8 disclosure in its provenance appendix;
where this file and the code disagree, the code and the appendix win.

**Severity at the time:** it invalidated the paper's "where the opening criterion stops being valid"
contribution and the E1/E3 failure narrative built on it. That contribution was **withdrawn**, and
the correction is now reported as a result instead — worth 11-33x in accuracy at fixed θ.

Discovered 2026-09-13 while measuring the operator on dynamically hard scenes. Triggered by an
adversarial novelty check that noticed `paper.tex` describes the acceptance test as a
*centre-of-mass* test while `barnes_hut.py` measures distance to the *geometric* centre.

---

## 1. The defect

`src/laniakea_hmmp/models/barnes_hut.py`, `_build_tree`:

```python
half = sz / 2.0
...
for o in range(8):
    ...
    cctr[d] += half if ((o >> d) & 1) else -half    # = parent_centre +/- sz/2
    add_node(cctr, half, depth + 1, node)           # child size = sz/2
```

The centre of an octant of a cell of side `sz` is at `parent_centre ± sz/4`. The code uses `± sz/2`,
**twice the correct offset**, so every non-root cell's recorded `cell_center` lies a full cell side
away from the box whose particles it describes.

Because the octant assignment itself uses the *parent's* recorded centre, the displacement compounds
down the tree: at depth `d` the recorded centre is `sz·(1 − 2^−d)` from the root centre instead of
the correct `sz/2·(1 − 2^−d)`.

## 2. Verification

`scripts/_diag_cell_geometry.py` tests the defining property of an octree cell — every member
particle lies inside `[centre ± size/2]` — which holds independently of any approximation:

| point set | cells violating their own box | worst offset (half-sides) |
|---|---|---|
| uniform random, n=2000 | 586 / 593 (**98.8%**) | **2.000** |
| Lumyn `binary_star`, n=600 | 184 / 185 (**99.5%**) | **2.000** |
| lognormal cloud, n=20000 | 4398 / 4452 (**98.8%**) | **2.000** |

A worst offset of exactly `2.000 half-sides` is the signature of a factor-two error. The root cell
scores 1.00–1.09, i.e. correct.

## 3. What it does and does not touch

| Component | Reads `cell_center`? | Affected |
|---|---|---|
| `"center"` opening test | **yes** | **corrupted** |
| `"surface"` opening test | **yes** | **corrupted** |
| `"com"` opening test (added this session) | no — reads `moments["com"]` | sound |
| `moments()` (monopole, COM, quadrupole) | no — computed from `leaf_of` and `pos` | sound |
| far-field force evaluation | no — uses `com` | sound |
| the octant *partition* below depth 1 | **yes** (uses parent's recorded centre) | **corrupted** |

So the multipole moments and the force evaluation are correct *given the grouping*; the grouping and
both geometric acceptance tests are not.

## 4. Decisive A/B (Lumyn `binary_star`, n=600, Q=256)

`scripts/_ab_cell_centres.py`, same tree build, historical offset vs corrected `sz/4`:

| criterion | θ | legacy force / cos / tidal | corrected force / cos / tidal |
|---|---|---|---|
| `center` | 0.5 | 2.149e-03 / 1.00000 / 3.588e-02 | **1.213e-04** / 1.00000 / **3.330e-03** |
| `center` | 0.6 | **1.006e+00 / −0.03067 / 1.228e+00** | 2.254e-04 / 1.00000 / 5.619e-03 |
| `center` | 0.7 | **1.006e+00 / −0.03067 / 6.566e+16** | 3.776e-04 / 1.00000 / 1.063e-02 |
| `com` | 0.7 | 2.592e-02 / 0.99966 / 1.214e-01 | 3.167e-04 / 1.00000 / 9.075e-03 |
| `surface` | 0.7 | 1.013e-03 / 1.00000 / 2.231e-02 | 7.808e-05 / 1.00000 / 2.229e-03 |

**The θ=0.70 collapse does not exist under the corrected geometry.** With `sz/4` centres the
geometric-centre criterion is well behaved at θ=0.7 (cosine 1.00000, tidal 1.06e-2).

Mechanism, confirmed by tracing a single query particle (`scripts/_diag_descent.py`): on a cell of
side 2805 the *geometric* centre sits 4857 from the query particle, so `size/dist = 0.578 < 0.7` and
the cell is admitted — while the cell's *centre of mass* is **0.805** away, because 30% of the total
mass is concentrated there. The multipole is expanded about the COM, so `r² = 0.648` and the
monopole force is evaluated at essentially zero separation. The legacy `center` test admitted **4
cells and stopped at depth 1**, versus 61 far cells over 14 levels for `com`. It is not a cell–cell
(M2L) effect; it is single-particle.

## 5. Consequences for the paper

1. **"Where the opening criterion stops being valid" (§sec:limits, Appendix H, E1, E3) is an
   artifact.** The catastrophe at θ=0.70 is produced by the cell-centre defect, not by any property
   of a Barnes–Hut acceptance test. With corrected centres there is no breakdown to report.
2. **The paper mis-describes its own criterion.** `paper.tex` writes the test about the cell centre
   of mass (l.198, l.834) and the abstract calls it "the centre-of-mass opening criterion"; the code
   measures distance to the geometric centre. Every verified production tree code (GADGET-2/3/4,
   SWIFT, AREPO, GIZMO, PKDGRAV3, ChaNGa) anchors on the COM and/or the actual `r_max`.
3. **The `"surface"` criterion is prior art**, shipped in ChaNGa and implied by Dehnen 2002's
   "improved and simple multipole acceptance criterion"; Warren & Salmon 1993 introduced the
   analytically bounded form. The "principled fix" framing is not novel.
4. **Every operator number measured with the default (`center`) path used a mis-built tree.** At the
   operating point θ=0.5 the effect is small but not negligible (binary_star: 2.15e-3 legacy vs
   1.21e-4 corrected), and the paper's reported values are not reproducible with a correct octree.
5. **A positive result is available instead.** Fixing the geometry improves accuracy ~18–20× at
   fixed θ on this scene, because the descent now admits the *right* cells. That is a correctness
   fix with a large measured payoff, and it needs no GPU.

## 6. Recommended actions

1. **Do not silently flip the default.** The flag `correct_cell_centres=False` preserves the
   historical behaviour so committed artifacts stay reproducible; `True` gives geometrically correct
   octant centres. Decide deliberately.
2. **Re-run the two headline operator measurements** (`scripts/exact_nbody.py`,
   `scripts/sweep_multipole_order.py`) with `com` + corrected centres, and re-state them.
3. **Remove or re-scope the θ=0.70 breakdown** from the abstract, §sec:limits, Appendix H and E3,
   and delete the "principled fix" novelty claim while keeping the measurement as a diagnostic.
4. **Add `tests/test_cell_geometry.py`** asserting every cell's particles lie inside
   `[centre ± size/2]`. This test fails on the legacy path and passes on the corrected one, so the
   defect cannot return.
5. **Re-check every consumer of `cell_center`** — `iter_interaction_batches` and anything in
   `scripts/` that builds a tree.

## 7. Reproduce

```bash
python scripts/_diag_cell_geometry.py     # ~99% of cells violate their own box (legacy)
python scripts/_diag_descent.py           # single-particle trace: geometric 4857 vs COM 0.805
python scripts/_ab_cell_centres.py        # legacy vs corrected, all three criteria, theta grid
```
