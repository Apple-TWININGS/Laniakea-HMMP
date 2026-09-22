# Next directions: what the HMMP operator can still do in cosmology simulation

*Written 2026-09-12 session continuation. Companion to `SALVAGE_2M3.md` (what survives) and
`HANDOFF.md` (project state). Scope: given that the operator cannot compete on speed with JZ-FMM /
jaxFMM and that its truncation bound is classical, identify directions that use the operator's
*measured* assets rather than its speed.*

---

## 0. The reframe this document is built on

Every prior attempt positioned the operator on the axes of **speed** or **general accuracy**. Both are
closed: JZ-FMM is GPU-native (`10⁷` particles in ~100 ms), jaxFMM is adaptive, and Dehnen 2002 already
gives a bound of the same shape. What is *not* closed is a cluster of assets that no competing work
has, because they are byproducts of this project's obsession with measuring its own error:

| Asset | Why it is not easily copied |
|---|---|
| **Sampled-query exact reference** (`O(Q·N)` brute force) | Concurrent work caps exact validation near `N~10⁵`; this reaches 2.3M |
| Measured **tidal / Hessian** error at scale (5–6× the force error) | Literature flags this qualitatively only (Dehnen 2014 §7.4) |
| **E3**: measured error in the **adjoint / VJP gradient** | A paper selling differentiability, measured; nobody else has |
| The **intermittent** centre-of-mass failure (E1 + E3) | A correctness result, not a performance result |
| Structural **momentum** non-conservation, energy unaffected | Mechanism, not just an observation |
| Per-cell geometry constant (E7): `C = 5.52` tidal / `8.90` force, 900/900 | The closest this project has come to a real bound |

None of these are speed. That is the good news.

---

## 1. Cross-repo contamination — fix before building anything

Two sibling repositories now disagree about the same numbers. `RESEARCH_DIRECTION.md` in the **Lumyn**
repository cites this project as supporting evidence:

注（2026-09-22）：下面引用的是对方仓库的**原文**，其中的名字保留不改（改引文就是清洗证据）。算子现在的名字就是 **Laniakea-HMMP**：2026-09-22 曾试改为 Diff-BH，当天已回滚（理由见 `CHECKS.md` 第 12 条）。

> 宇宙学图（Laniakea-HMMP）| 力相对误差 0.019、方向余弦 0.9998；**500K 时优于 Graph Transformer
> （0.0277 vs 0.0320，t=−28.2）** | ✅ 强

The second half is the **density-reconstruction** comparison, withdrawn from this project for a target
leak. `RERUN_PLAN.md` states that every number in that comparison "belongs to a task that measured
almost nothing", and `HANDOFF.md` §5 records a **non-leaky** control at 100K in which HMMP **lost** to
a Graph Transformer (`0.027378` vs `0.025726`). The direction document's evidence therefore points the
wrong way.

Three concrete actions:

1. **Correct `lumyn/docs/RESEARCH_DIRECTION.md` §2.1.** The operator-level numbers (force rel err
   0.019, cosine 0.9998) are valid and can stay; the 500K reconstruction claim must be removed or
   marked withdrawn, and the non-leaky control result substituted. The leaked artifacts
   (`outputs/baseline_500k*.json`) are still committed here and are the source of the confusion — a
   banner in `PROVENANCE.md` is not enough when a sibling repo reads the raw JSON.
2. **Reconcile with `lumyn/docs/PAPER_STATUS.md` §二·五.** That file shows Lumyn's Experiment A was
   *already run* and its substitution claim **falsified** (the conservation critic degrades −11.4pp on
   the OOD-weak split, opposite to the prediction). `RESEARCH_DIRECTION.md` still proposes that
   experiment as future work. The direction document is both stale and citing retracted evidence.
3. **Fix `scripts/bridge_lumyn_critic.py:39`.** Its default is
   `LUMYN_PATH = r"D:\my_projects\lumyn_v14"`, which **does not exist on this machine** (`Test-Path`
   → False), so the bridge cannot run as committed. Lumyn's critic *does* import cleanly from the
   GitHub clone — verified this session:
   `from lumyn.eval.conservation_critic import conservation_channels` →
   `DEFAULT_CHANNELS = ('angular', 'momentum')` — so pointing the default at the clone is a one-line
   fix.

Until these are done, every conclusion drawn by one repo about the other is unsafe.

---

## 2. The gap: Lumyn has the task, this project has the tool

Lumyn is a physics-grounded scene-generation engine that inverts initial conditions by gradient
descent through an N-body integration. Its own docs state the bottleneck:

| Lumyn needs | What Lumyn has | What this project has |
|---|---|---|
| A differentiable `O(N log N)` force kernel | `scientific/adjoint.py` uses **dense `O(N²)` NumPy** acceleration (`pos[:,None,:] - pos[None,:,:]`, line 30); `physics/barnes_hut.py` is **non-differentiable NumPy** | Differentiable, `O(N log N)`, validated to 2.3M |
| Inversion that scales | Self-test uses `n = 8`; `physics/README.md` limitation 4 and `scientific/README.md` limitation 5 both say that beyond a few hundred particles a Barnes–Hut tree plus GPU is required | 2.3M |
| Characterisation of gradient error | none | E3: amplification factor, cosine, 33% blow-up rate |
| **A downstream gradient-based task** | ✅ gradient-guided inversion | ❌ withdrawn with the reconstruction application |

**This project has the tool and no task; Lumyn has the task and no scale.** That symmetry is the
opening.

It is worth noting that Lumyn's own first inversion attempt failed for a defect of the same family as
this project's: `PAPER_STATUS.md` §二·五·一 records that the gradient **never reached the optimised
tensor** (0 of 50 backward passes hit it, because `DifferentiableNBody.__init__` calls `.detach()`),
so all four critics scored *worse than not optimising at all*. Both repositories have now been burned
by a silently-broken gradient path.

---

## 3. Directions

Each is stated with its reusable assets, CPU feasibility, a **falsifiable prediction**, and what would
kill it. Ordered by (value × feasibility) / cost.

### D1 — Scale gradient-guided inversion with the HMMP operator

**Claim.** Replace Lumyn's dense-NumPy `acceleration()` in `scientific/adjoint.py` with the HMMP
operator and push its initial-condition inversion from `N ≈ 8` to `N ≈ 10⁴–10⁵`, then test whether
the measured adjoint error **predicts** whether the inversion converges.

**Why this is the strongest option.** It is the downstream gradient task this project lost — and unlike
the withdrawn reconstruction it is **structurally leak-proof**: the target is a *physical final state*,
and the validator is conservation laws. There is no label to leak, because there is no label.

**Reusable assets.** `exact_field.exact_force_and_tidal` (exact reference at sampled nodes);
`build_interaction_list(query_nodes=…)`; the E3 harness (`eval_vjp_error.py`, `summarize_e3.py`);
Lumyn's `PhysicsGuidedSampler`, `PhysicsLosses`, `presets`, and `conservation_channels`.

**Falsifiable prediction.** E3's amplification factor, measured independently on the same
configuration, brackets the inversion's convergence: configurations with amplification `< 1` converge;
those in the θ=0.70 failure regime do not. **If inversion quality is uncorrelated with the measured
amplification factor, the framing fails** — and that is a result worth having, because it would mean
the adjoint-error measurement does not transfer to a downstream task.

**CPU feasibility.** High. `N = 10⁴` inversion with an `O(N log N)` operator and a few hundred
optimisation steps is minutes on CPU.

**Kill conditions.** (a) Inversion fails to beat the no-optimisation baseline at any N tested (this is
exactly the sanity gate Lumyn already adopted: `final_shape_error < init_shape_error`, else raise);
(b) convergence is dominated by problem conditioning rather than operator error, leaving no signal to
attribute.

---

### D2 — Re-measure the θ failure on dynamically hard scenes

**Claim.** The intermittent centre-of-mass failure onset moves to **lower θ** on configurations with
deep central wells and close encounters than the θ=0.70 measured on random lognormal clouds.

**Why it matters, and why it is the crux.** Salmon & Warren (1994) already established the threshold
θ < 1/√3 ≈ 0.577, so "the criterion has a threshold" has no novelty. But this project's failure was
measured on *random clouds*. If a `galaxy_collision`-type scene fails at **θ ≈ 0.5** — inside the range
production settings actually use — the finding converts from a textbook threshold into a practical
hazard. If it does not move, the direction is a curiosity and should be dropped. **This single
measurement decides whether D2 (and the practical framing of the whole failure-mode line) is worth
anything.**

**Reusable assets.** Lumyn's `presets`: `galaxy_collision`, `spiral_galaxy`, `globular_cluster`,
`binary_star` — real scenes with documented fields. `metrics.PhysicsMetrics` for drift. The existing
θ-sweep scripts and `summarize_e3.py`.

**Falsifiable prediction.** On a close-encounter scene at a fixed θ, the blow-up fraction over 15
seeds is **higher** than on a lognormal cloud, and the onset θ is **lower** than 0.70.

**CPU feasibility.** High — this is the cheapest experiment in this document.

**Kill conditions.** Onset stays at θ ≥ 0.65 across all four presets, or the failure is confined to
configurations no production code would run.

---

### D3 — "Silent interaction loss" as a systematic failure class

**Claim.** Near/far-decomposition gravity operators fail *silently*, and standard small-N smoke tests
are structurally blind to it. Two independent codebases, found by two independent routes:

| | Mechanism | Symptom |
|---|---|---|
| **Diff-BH** | θ=0.70 centre-of-mass criterion admits a cell overlapping the query particle → `r² → ε²`, `1/r³ → 10¹²` | 5/15 seeds catastrophically wrong, gradient cosine → 0.000000; θ≤0.60 clean on all seeds |
| **Lumyn** `physics/barnes_hut.py:124–135` | leaves skipped in the far-field loop → **cross-leaf pairs are in neither the near field (leaf-internal only) nor the far field (leaves skipped)**, so their force is discarded | ~90% error on an N=200 cloud, while a two-body orbit looked correct because two particles are always in the same leaf |

Both are "the near/far split drops or corrupts interactions, and the test suite cannot see it". The
second is especially instructive: the bug is invisible precisely *because* the standard smoke test
(two-body orbit) keeps both particles in one leaf.

**Deliverable.** A cross-regime audit protocol, and the two instances as evidence that this is a class
rather than an accident. Note that Lumyn's fix comment already frames the correct traversal
("criterion passes → COM monopole; fails and internal → recurse; fails and leaf → sum exactly"),
which is exactly the discipline this project's `surface` criterion enforces from a different angle.

**CPU feasibility.** High — Lumyn's N=200 reproduction is seconds.

**Kill conditions.** The two instances turn out to share a superficial rather than a structural cause.

---

### D4 — Conservation channels as label-free CI for the operator

**Claim.** A conservation-law critic is a cheap regression test that detects when a *memory or
performance* change to an approximate operator has silently changed the physics.

**Why it is needed here specifically.** `barnes_hut.py:362` breaks out of the tree descent once
`total_kept >= max_interactions`, so the interaction-list cap **truncates interactions** rather than
merely bounding memory. Any "optimisation" that introduces or tightens such a cap changes the operator,
and nothing in the current test suite would catch it. A conservation-channel test would.

**Reusable assets.** Lumyn's `eval/conservation_critic.conservation_channels` (imports cleanly from the
clone; `DEFAULT_CHANNELS = ('angular', 'momentum')`); the existing `bridge_lumyn_critic.py`; this
project's `outputs/conservation_drift.json` and its momentum/energy separation.

**Falsifiable prediction.** Running the operator with and without a cap at matched θ produces
conservation-channel values separated by more than seed noise, while the force-error table may not
distinguish them.

**CPU feasibility.** High.

**Kill conditions.** Channel values are dominated by integrator choice rather than by the operator, so
the test cannot attribute a change.

---

## 4. Recommended order

1. **Fix the three contamination items in §1.** Everything else is built on them.
2. **Run D2 first.** It is the cheapest, and its outcome determines whether the failure-mode line has
   practical relevance or is a curiosity. Do not invest in D1's framing before knowing this.
3. **Then D1.** It is the highest-value direction and the only one that supplies this project with a
   leak-free downstream gradient task — but it is only worth framing around operator error if D2 shows
   the error matters at operating settings.
4. **D3 and D4 opportunistically.** Both are cheap and both harden the story; D3 in particular turns
   two private bug hunts into a transferable methodological claim.

**Standing rule (from `HANDOFF.md` §10, and it has already cost this project once):** any direction
expected to take more than a day gets a novelty check before the investment. D1 and D2 are both in
that class.
