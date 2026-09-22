# Next directions: what, if anything, this project should take to a machine-learning venue

*Written 2026-09-22. Companion to `VENUE_DECISION.md` (what goes where, and why one paper) and
`NEXT_DIRECTIONS_COSMOLOGY.md` (the analogous list for the domain side). Scope: the question "could
the periodic-boundary / tree-PM line be an ICML paper, and if not, what could?" is asked often enough
that the answer belongs on disk.*

---

## 0. The short answer

**The periodic-boundary / tree-PM line is not an ICML paper.** It is a good follow-up, and its home is
a domain journal (MNRAS / JCAP / a second ApJS paper). §1 gives the four reasons, in the order a
reviewer would raise them.

**Nothing currently in this repository is an ICML paper.** The operator is deliberately classical, so
the first question at an ML venue -- *what is the new architecture* -- has no answer, which
`VENUE_DECISION.md` already records. What this project uniquely owns is not a model but a
**measurement discipline**: an exact per-interaction remainder bound for the second derivative, the
demonstration that the natural cheap estimator of that error fails, and the demonstration that a
constant calibrated on one population does not transfer.

**So the ML question is not "which venue", it is "is there a learning task here whose dependent
variable the bound actually moves".** §2 is about that, and it is the part that decides everything
else. §3 lists four directions with the first falsifiable experiment for each.

---

## 1. Why periodic boundary conditions / tree-PM is not the ICML direction

The line itself is good and is recorded in the paper as future work plus a disclosed boundary
condition (section 4.6, and `CHECKS.md` items 20 and 23). What it is not is a *paper for ICML*.

| Objection | Detail |
|---|---|
| **The scheme is 40 years old** | tree-PM is Hockney & Eastwood (1988) and is the standard split in GADGET-class codes. "We made an established scheme differentiable" is an engineering extension; ICML's novelty bar treats that as insufficient on its own. |
| **The ML content is empty** | No new architecture, no new objective, no new learning theory. A differentiable simulator earns an ML venue only by **buying a learning result** with it. |
| **The evaluation would have to be a learning task, and this project has already been burned by one** | `PROVENANCE.md` §3.0 and D1c: the density-regression target is a deterministic function of the input positions (Bayes-optimal MSE exactly 0; a 262k-entry lookup attains it, measured). An ICML paper needs a downstream task, and this repository's one attempt at a downstream task was ill-posed. |
| **It would force a change of statistic** | Re-expressing the operator's force error on the peculiar field takes it from `2.7e-3` to a median of `4.8`, because the two fields differ by the box background (`outputs/isolated_convention_penalty.json`). A periodic version would need a norm-based force statistic -- which is what periodic codes quote, and which would break comparability with every force row in the paper. |

**Where it should go instead.** A domain paper: *"A periodic, differentiable tree-PM operator with a
certified second-derivative remainder"*. The audience that needs it is the field-level-inference
community, which is real and growing, and in that community the bound is a headline rather than a
liability. It also matches what `VENUE_DECISION.md` said a legitimate second paper needs: new content,
not this paper re-cut.

**Mechanics that constrain the timing, not the choice.** AAS and ICML both forbid overlapping
consideration (`VENUE_DECISION.md` quotes both), so no sequencing can have the two in review at once.
The repository already keeps `paper_icml.tex` gitignored so that a *genuinely different* paper could
still be submitted double-anonymously. That arrangement should be preserved exactly as it is.

---

## 2. The gate: establish that the task is well-posed before investing in any of §3

Every direction below needs a learning task, and the one this project tried was ill-posed. **The first
experiment is therefore not any of them; it is a well-posedness check on whichever task is proposed.**

The template is `scripts/density_target_circularity.py`, which killed the previous one and **exits
non-zero if the circularity does not hold** -- a check written to be falsifiable in the direction that
would have cost the project. The same shape applies to any new task:

1. Can the proposed target be reconstructed from the *inputs* by a baseline with no learning in it
   (a lookup, a k-NN smoother, a deterministic function of the features)? If yes, the Bayes floor is
   0 and the task measures nothing. Report the floor **and the ceiling**, not just the floor.
2. Is the target a deterministic function of the features the model sees, at the granularity the model
   predicts? The previous failure was of exactly this kind and was invisible from the metric.
3. Does the no-optimisation / no-training baseline already reach within noise of the proposed method?

**Cost:** hours, and it has already paid for itself once. **Rule, restated from
`NEXT_DIRECTIONS_COSMOLOGY.md` §4 because it has cost this project twice: any direction expected to
take more than a day gets a falsifiability check first.**

---

## 3. Directions

Each is stated with the *dependent variable* an ML reviewer will ask for, the assets that already
exist, the first falsifiable experiment, feasibility, and what would kill it.

### M1 -- The remainder bound as a control signal for adaptive accuracy

**Claim.** Inside a gradient-based inference loop, allocating accuracy *spatially* from a **certified**
remainder bound beats uniform accuracy at matched compute -- and beats a tuned heuristic opening angle,
which is the thing that has to be shown.

**Dependent variable.** Downstream inference quality at matched wall-clock or matched interaction
count -- not operator error. E.g. reconstruction error against iteration budget, or the iteration at
which an optimiser reaches a target loss.

**Reusable assets.** The bound and its exact per-order constants (`app:secondorder`); the
order-general far field (`multipole_any_order.py`) that makes per-region order a free parameter; the
VJP harness (`eval_vjp_error.py`); the measured amplification result, which says the per-node tensor
error is *conservative* for the gradient -- i.e. there is headroom to spend.

**Falsifiable prediction, and the honest obstacle.** The prediction is that bound-driven allocation
reaches a given downstream quality with fewer interactions than a global theta. **The obstacle is our
own E7 result**: `sup K` is finite but the constant does not survive a geometry holdout (the spherical
shell violates it at 13/90 held-out samples; `app:percell`). So the claim that *can* survive is the
weaker, sharper one: **the bound ranks where accuracy is needed well enough to steer allocation, even
though its constant does not transfer.** If bound-driven allocation does no better than ranking by a
cheap proxy (local density, r_k), M1 is dead -- and that is a one-day experiment, not a paper.

**Feasibility.** High on CPU for `N` up to `10^5`.

**Kill conditions.** (a) Allocation by the bound is indistinguishable from allocation by a density
proxy at matched cost; (b) the downstream task fails the §2 gate.

---

### M2 -- A certified teacher for error-targeted training

**Claim.** When a surrogate is trained to imitate a hierarchical operator, the **certified** teacher
error says *where* the student must be accurate: sampling or weighting training points by the
teacher's remainder beats uncertainty-based active learning at matched teacher budget.

**Dependent variable.** Student accuracy at matched teacher calls.

**Reusable assets.** The exact reference at sampled nodes (`O(Q·N)`); the bound; the k-NN and PM
baselines for context; the withdrawn campaign's *protocols* (not its results), which already contain
the leak-free feature construction and the matched-protocol discipline
(`tests/test_graph_features.py` fails if either defect returns).

**Falsifiable prediction.** Error-targeted sample selection reaches a target student error with fewer
teacher evaluations than entropy/uncertainty selection **on a task that passes §2**.

**Feasibility.** Medium: it needs a surrogate and a task, so it is the most expensive of the four.

**Kill conditions.** The task fails §2; or uncertainty-based selection wins, in which case the
certificate adds nothing over a confidence score.

---

### M3 -- A benchmark and negative-results paper (Datasets & Benchmarks, not the ICML main track)

**Claim.** Differentiable gravity operators need a benchmark with **certified** reference errors, and
the field's natural self-checks do not work. The negative results here are the contribution:

| Negative result | Status |
|---|---|
| Self-certification by the operator's own surplus is not a bound -- honest at the median, five orders of magnitude wrong at its worst node | measured, 30 runs over four tree sizes |
| The per-interaction constant does not survive a geometry holdout | measured, E7 |
| The order-shift constant is cloud-specific; on real data only its **direction** transfers | measured, `app:percell` |
| An acceptance criterion can fail *silently* and intermittently (D8, and a second instance in a sibling codebase) | measured |
| k-NN and mesh baselines at matched cost | measured, `app:baseline` |

**Why this venue and not ICML's main track.** D&B rewards exactly "here is a benchmark, here are the
reference values, here is what the obvious baselines do, and here is what does not work". It is the
lowest-risk ML-venue paper available from the current assets and needs **no new experiments** -- the
work is packaging, a task-independent metric definition, and a reference implementation.

**Dependent variable.** None needed in the M1/M2 sense: the artifact *is* the contribution.

**Kill conditions.** A concurrent benchmark already covers the same operators (check first; this
project has a literature-check habit for exactly this).

---

### M4 -- The theory extension

**Claim.** The second-derivative remainder can be derived for a broader class of differentiable
hierarchical operators (not only a truncated multipole far field): any operator whose error is a sum
over admitted cells with a known per-cell remainder.

**Why it is the "legitimate second paper" `VENUE_DECISION.md` named.** It adds theorems, not prose.

**Dependent variable.** None; it is a theory paper, and the venues for it are numerics/applied-maths as
much as ML.

**Honest assessment.** Highest ceiling, largest cost, and the risk that the generalisation is
straightforward once stated -- which would make it a lemma, not a paper. Needs its own novelty check
before any investment.

---

## 4. Recommended order

1. **Nothing at all, until the ApJS submission is out.** The paper is not submitted yet, and every
   direction here either depends on it or competes with it for the same hours. `CHECKS.md` §3 is the
   list of what is actually outstanding.
2. **Do the §2 well-posedness check on the first candidate task.** One day, and it is the step that
   killed the previous direction before it cost a campaign. Report the floor *and* the ceiling.
3. **Then M1**, which is the only direction whose claim is already falsifiable in a day and whose
   success does not require a new architecture.
4. **M3 in parallel**, because it needs no new experiments and its assets are all committed already.
5. **M2 and M4 only after a novelty check**, per the standing rule.

## 5. What must not happen

- **Do not re-cut the ApJS paper for ICML.** `VENUE_DECISION.md` settled this with the publishers' own
  words; the ICML-format build exists so that a *different* paper stays possible, not as a fallback.
- **Do not let a downstream task in without the §2 gate.** The last one was ill-posed and its metric
  could not reveal it; the leak was the *second* problem, not the first.
- **Do not quote the tree-PM line as an ML contribution.** It is a domain result and it is already
  disclosed as a boundary condition.
