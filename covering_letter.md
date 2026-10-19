# Covering Letter

**Date:** 2026-09-15

**To:** The Editors, The Astrophysical Journal Supplement Series

**Re:** Submission of *"Differentiable Barnes–Hut Gravity: A Provable Second-Derivative Error
Bound, and Its Validation at 16.7 Million Particles"*

Dear Editors,

We are pleased to submit our manuscript, *Differentiable Barnes–Hut Gravity: A Provable
Second-Derivative Error Bound, and Its Validation at 16.7 Million Particles*, for consideration in
the ApJS *software and computing* / *analysis techniques* category.

## Summary of the work

Production cosmology codes replace the $O(N^2)$ pairwise gravity sum with a truncated multipole
expansion, and the error of that replacement is controlled by a heuristic opening angle rather than
by a stated remainder. The published remainders for tree and fast-multipole operators — including
Dehnen (2002) and the classical FMM error analysis — bound the **potential**. Gradient-based
inference does not use the potential: it differentiates the force, so what enters a vector–Jacobian
product is the Hessian of the potential, the tidal tensor. **That remainder did not exist.**

We derive it: a per-interaction remainder bound for the **second** derivative of a truncated
multipole expansion, Dehnen-shaped but one derivative higher, with **exact** rather than fitted
per-order constants and explicit dependence on the multipole order, the size-to-distance ratio, and
the cell's mass distribution. We then implement the operator it describes — **Laniakea-HMMP**, a
differentiable Barnes–Hut tree (the name is the operator's, inherited from the project
  it grew out of; it is unrelated to the Laniakea Supercluster, and no supercluster data enter
  any result here) whose per-node interaction list is split explicitly into an exact
near field (leaf direct sums) and a truncated multipole far field, with the octree and its
interaction list cached across evaluations so that repeated calls on a fixed particle set rebuild
neither. The tree *structure* is fixed geometry and carries no gradient; the multipole moments are
computed with differentiable tensor operations, so the operator is differentiable end-to-end.

**Scope.** This paper is about the operator and its error. We make no downstream reconstruction or
surrogate-accuracy claim; the experiments are force- and second-derivative-accuracy experiments, and
the ground truth throughout is the brute-force exact $O(N^2)$ sum itself, not a simulated or learned
target.

## Main results (all measured, all traceable to a committed artifact)

- **The bound holds interaction by interaction, and it is not a loose formality.** Against measured
  single-cell remainders it is tight to $11$–$48\times$ with **no violation**; on the real CAMELS
  $L25n256$ snapshot at $2.3$M particles it is verified over the **$1.64$M far interactions the tree
  actually admits**, and again at the paper's title scale of $16.7$M particles, at **$426\times$ and
  $436\times$ median looseness**. Across six float64 runs at $2.3$M and one at $16.7$M, under all
  three acceptance criteria, there are **zero violations over $13{,}312$ sampled nodes**.
- **The length that enters the bound is not the cell's size.** The expansion is about the centre of
  mass, so the remainder is controlled by the distance from the **centre of mass** to the farthest
  particle. The two differ by up to $1.73\times$ for a corner-concentrated cell, and the measured
  dilation is $0.693$–$0.837$ for uniform ones. The consequence is a statement we have not seen made
  elsewhere: **a size-based opening test at fixed $\theta$ is not a fixed error bound.**
- **Accuracy depends only weakly on $N$.** Across a $1678\times$ range in particle count the force
  error moves by a factor of $1.7$ (monopole) and $2.0$ (quadrupole). The operator's error is set by
  the opening angle, as the bound says.
- **The second derivative is worse than the force, by a factor that grows with $N$**: $2.6$–$5.5$
  (monopole) and $2.9$–$7.3$ (quadrupole) over $10^4$–$2.3$M, rising to $10.8$ and $16.0$ at
  $16.7$M. This is the quantitative content of Dehnen's qualitative remark that the accuracy of the
  gradient approximation is lower than that for the acceleration.
- **The gradient a field-level reconstruction actually uses behaves better than the tensor.**
  Differentiating a density-weighted tidal energy $L=\sum_i w_i\|T_i\|_F^2$ through both the exact
  field and the operator, the vector–Jacobian product **contracts** rather than amplifies in every
  configuration measured at $p=0$: the amplification factor is below one throughout, maximum $0.76$, with no
  failures at any $\theta$ tested. Per-node errors partially cancel in the adjoint sum, so quoting
  the per-node tidal error as the error of a reconstruction errs on the **safe** side — a direction
  that favours the operator, and that we did not assume going in. We also test the downstream
  question directly rather than inferring it: minimising that objective by gradient descent *through
  the operator* falls by $68\times$ across six arms at direction cosine $1.000000$. The informative
  part is what does *not* track it — the amplification factor spans $3.1\times$ across those arms
  while the convergence ratio is flat to $0.7\%$ — so we state explicitly that the per-node
  amplification factor does **not** predict downstream convergence, and do not claim that it does.
- **The mean is not a bound, and the operator cannot certify itself.** The worst query node is
  $10$–$35\times$ worse than the mean error. Self-certification by the operator's own next-order
  surplus — the natural "is my multipole order enough?" test — is honest at the median and
  understates the true error by five orders of magnitude at its worst node, across four tree sizes and
  30 seed-runs. Both are reasons a consumer needs a stated bound rather than a statistic.
- **Multipole order pays off at scale.** At $\theta=0.5$ the quadrupole improves the force by
  $3.0$–$4.2\times$ and the tidal error by $3.0$–$3.2\times$ over the full range.
- **The acceptance criterion has a silent failure mode, and we found and fixed it.** The
  centre-of-mass test at $\theta=0.70$ admits a cell overlapping the query particle; $r\to0$ and the
  error diverges, intermittently — $5$ of $15$ seeds, with the gradient cosine collapsing to
  $0.000000$, while $\theta\le0.60$ is clean on the same code path, so no well-behaved run warns
  you. A distance-to-cell criterion ($\texttt{--opening-mode surface}$, shipped) removes the failure
  entirely: $0$ of $15$ seeds at every $\theta$, $107\times$ better at the median at $\theta=0.70$.
- **A defect we disclosed, and what it was worth.** While assembling the paper we found that the
  octree's recorded cell centres were offset by a full cell side (defect D8). Correcting it is worth
  **$11$–$23\times$** in accuracy at fixed $\theta$ and costs nothing. Every accuracy number above
  is post-correction; a "failure mode" section that earlier drafts carried no longer exists, because
  the failure was ours.

## Scope and limitations

We state these in the paper and repeat them here so the Editors can weigh the submission
accordingly.

- The bound is **conditional**. It is stated under assumptions A1–A3, and the layer-count factor
  $(1-\beta^{K})/(1-\beta)$ and the absolute constant $C_p$ remain **unverified** in the paper. What
  is verified, against brute force and at scale, is the bound's behaviour in $\theta$ and in the
  multipole order. We do not present it as an unconditional guarantee.
- The operator is **not adaptive**: the interaction list is cached, so any change to the particle
  positions invalidates the tree. That is what makes sub-quadratic memory possible and what makes it
  unsuitable as a drop-in replacement inside a simulation loop.
- At the smallest $N$ we measure, the tree is **slower** than the direct sum, and we do not quote a
  crossover point we have not measured. We also quote **no complexity class**: our scaling benchmark
  generates clouds at a fixed box length, so density rises with $N$ and the admitted far-interaction
  count grows $71\times$ over a $20\times$ range in $N$ — faster than the $O(N\log N)$ reference the
  same comparison prints. We state this as a limitation of the scaling evidence rather than assert
  the exponent.
- The $2.3$M and $16.7$M accuracy numbers are **sampled** ($Q=2{,}048$ and $Q=1{,}024$ query nodes
  against the exact sum, which is $O(Q\cdot N)$ rather than $O(N^2)$), and we quote their sampling
  uncertainty: $1.2$–$1.7\%$ at $2.3$M, and $2.0$–$7.3\%$ at $16.7$M, where the force rows are
  heavy-tailed. Order and $N$ dependences are stated as *factors* rather than absolute values for
  this reason.
- An earlier version of this work reported a downstream **density-reconstruction** application.

## Withdrawn experiments

An earlier version of this work trained models to regress per-particle log-density from node
features and compared them against graph baselines. **We withdrew that application entirely**, and
the reason is stronger than the defect that first prompted it.

Node features were built as $x=[\log(1+\rho),\,\sigma_v]$, where $\rho$ is the *regression target*
and $\sigma_v$ was a global constant broadcast to every node — so the first feature was bit-identical
to the target (maximum absolute difference $0$, Pearson $r=1.0$) and the second carried no
information. Every model in that comparison sat at or near the predict-the-mean floor. Repairing the
features did not rescue the benchmark: **the target is a deterministic function of the particles'
positions**, so the Bayes-optimal MSE of that regression is **$0$**, not the $\approx0.032$ floor the
comparison assumed. A position-only $k$-nearest-neighbour smoother that trains nothing reaches
$2.6\times10^{-4}$, $58\times$ better than the best operator run. The benchmark is therefore
ill-posed for a meaningful comparison, not merely leaky, and with leak-free features and a matched
protocol a graph transformer and this operator are **statistically indistinguishable** at $10^5$
(the transformer ahead on MSE at $10^5$ in 3 of 5 seeds, the operator ahead in 6 of 6 at $5\times10^5$
and $10^6$, but the transformer ahead on the power spectrum by $5$–$12\times$ throughout — no
configuration wins both).

**No result in this paper depends on that application.** The operator experiments take only positions
and masses as input, and their ground truth is the brute-force sum. The defect, its evidence and the
control are recorded in Appendix H (*Disclosed defects and provenance*) and in
`docs/PROVENANCE.md`; the withdrawn task's artifacts are kept as the evidence *for* the withdrawal.

## Novelty, stated narrowly

We are careful not to claim priority for the existence of a derivative remainder. The one document we
identified as the most plausible place for one to hide — Cheng, Greengard & Rokhlin (1999), the
classical FMM error analysis — **we obtained and read**. It bounds the potential in Theorems 2.1–2.5,
with Theorems 2.6–2.7 being exact identities carrying no remainder at all; exhaustive counts over all
31 pages return zero for `derivative`, `gradient`, `Hessian` and `second derivative`. The paper
states that finding rather than a hope. What we claim is the second-derivative remainder for a
truncated multipole expansion, and its verification at scale.

## What to look at

1. **The bound and its verification (Section 3.3 and Section 4.2).** Proposition 3.1 is the far-field
   truncation remainder; Appendix B gives its proof, including why the monopole's leading remainder
   carries $R^2$ rather than $R$.
2. **The second-derivative law and what it predicts (Section 4.5, `sec:order`).** The order-shift
   product, measured on real CAMELS data and on controlled synthetic clouds, and where it does *not*
   match the bound's own $\theta^{p+2}$ — reported as measured, not trimmed. Appendix C states the
   law itself, with the exact per-order constants.
3. **The gradient measurement (Section 4.4, `sec:vjp`).** The vector–Jacobian product, and the reason
   it contracts.
4. **The operator's composition and caching (Section 3.2).** The three-term split
   $a^{\mathrm{phys}}=a^{\mathrm{graph}}+a^{\mathrm{leaf}}+a^{\mathrm{far}}$, of which only the far
   term carries truncation error.
5. **Reproducibility and disclosed defects (Appendices H and N).** Every number is produced by a
   script in the accompanying repository, at tag `v1.6-paper` — the tag `paper.tex` itself cites, and
   the only one that carries the D8 geometry fix. `scripts/audit_table_sources.py` mechanically
   checks that every row of the paper's main accuracy table resolves to a committed artifact. The
   terms on which the repository is made available are stated in the manuscript's data-availability
   statement.

## Publication

We intend to post a preprint to arXiv (astro-ph.IM, cross-listed cs.LG) at or before submission. We
are not submitting this work anywhere else, in any form.

We would be glad to answer any questions.

Sincerely,

The Authors

---

## Appendix: reviewer materials

- **Main paper:** `paper.tex` (AASTeX v6.3.1, the AAS Journals version).
- **Theory note:** `docs/DERIVATION.md` — the bound's assumptions A1–A3, the derivation of the
  multipole remainder, and the closure of Steps 1–4 (mirrors Appendix B).
- **Provenance:** `docs/PROVENANCE.md` — maps every number in the paper to the artifact that produced
  it, including the artifacts behind the withdrawn experiments; and
  `docs/provenance/artifacts/MANIFEST.md`, the curated artifact directory the paper's numbers resolve
  into.
- **Reproduction:** `README.md` (setup + workflow); `docs/REPRODUCTION.md` (step-by-step protocol);
  `docs/ERRATA_FORMULAS.md` (the open formula-level questions, kept open rather than closed by
  wording).
- **Code (`scripts/`)** — script $\rightarrow$ result:
  - `exact_nbody_sampled.py` — sampled-query brute-force reference for force **and** Jacobian, at
    $N$ up to $16.7$M (Section 4.2, `tab:sampled`).
  - `error_law_bound.py` — the second-derivative bound and the per-order constants, checked against
    finite differences.
  - `sweep_multipole_order_tidal.py` — the $p\times\theta$ error-ratio grid for force and tidal
    (Section 4.5).
  - `eval_vjp_error.py` — the vector–Jacobian product measurement (Section 4.4).
  - `probe_cell_geometry_constant.py` — the per-cell geometry constant (Section 4.5).
  - `benchmark_memory.py`, `scaling.py` — peak memory and forward-pass scaling (Section 4.9).
  - `audit_table_sources.py` — the table-to-artifact audit.
- **Data:** CAMELS IllustrisTNG $L25n256$, realisation `CV_14`, `snapshot_014`. Reader in
  `src/laniakea_hmmp/data/camels.py`; downloader in `scripts/download_camels.py` (public Flatiron
  mirror).
