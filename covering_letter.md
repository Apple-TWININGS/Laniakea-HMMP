# Covering Letter

**Date:** 2026-09-10

**To:** The ICML Programme Committee (AI4Science)

**Re:** Submission of *"Differentiable Barnes–Hut: A Hierarchical Multipole Operator with a
Verified Truncation Bound, at 2.3M Particles"*

Dear Editors / Programme Committee,

We are pleased to submit our manuscript, *Differentiable Barnes–Hut: A Hierarchical Multipole
Operator with a Verified Truncation Bound, at 2.3M Particles*, for consideration at the
AI4Science track.

## Summary of the work

Production cosmology codes replace the $O(N^2)$ pairwise gravity sum with a truncated multipole
expansion, but those kernels are hand-tuned, non-differentiable, and their error is controlled by a
heuristic opening angle rather than by a stated remainder. Our paper studies **one operator**: a
differentiable Barnes–Hut tree whose per-node interaction list is split explicitly into an exact
near field (leaf direct sums) and a truncated multipole far field, with the octree and its
interaction list **cached across evaluations** so that repeated calls on a fixed particle set
rebuild neither. The tree *structure* is fixed geometry and carries no gradient; the multipole
moments are computed with differentiable tensor operations, so the forward map of fixed physical
feature $\to$ learned update is differentiable end-to-end. We give a **remainder bound on the
far-field truncation** — Proposition 3.1, of the form
$\gamma\,C_p (R/r)^{p+2}\|h\| (1-\beta^{K})/(1-\beta)$ — and, rather than asserting it, we test its
structural predictions directly.

**Scope.** This paper is about the operator and its error. We make no downstream reconstruction or
surrogate-accuracy claim; the experiments are force-accuracy and cost experiments, and the ground
truth throughout is the brute-force exact $O(N^2)$ sum itself, not a simulated or learned target.

## Main results (all measured and reproducible)

- **The bound's order dependence is verified, not asserted.** Raising the multipole order by one
  multiplies the truncation error by $R/r$, and since a cell is admitted only when $R/r<\theta$, the
  measured ratio of consecutive-order errors times $\theta$ must be constant. Over **21**
  $(N,\theta)$ settings ($N\in\{2{,}000,\,8{,}000,\,32{,}000\}$, $\theta\in[0.15,0.60]$) it is
  **$1.171843 \pm 0.064655$**, a relative scatter of **$5.5174\%$** (Section 4.2, Table 2).
- **Agreement with an exact N-body force.** At $N=2{,}000$, $\theta=0.5$ the *complete* operator —
  exact near-leaf sums **plus** the truncated monopole far field — matches the brute-force exact
  Newtonian acceleration to global relative error **$0.019235$** with direction cosine
  **$0.999815$** (Section 4.1). All accuracy numbers are on the complete operator, never on the far
  field alone.
- **Correction of an earlier multipole bug.** A wrong quadrupole far-field term made the far field
  roughly $20\times$ *worse* than the monopole; with the corrected form, at $\theta=0.5$ the
  quadrupole cuts the relative force error from $0.038582$/$0.040265$/$0.041258$ to
  $0.016101$/$0.016555$/$0.018094$ for $N=32{,}000$/$8{,}000$/$2{,}000$ (a factor of $2.28$–$2.43$),
  and raises the direction cosine from $\approx0.99927$ to $\approx0.99984$.
- **Cost profile.** Forward-pass time grows $20.245353\times$ over $N=1000\to20{,}000$
  ($0.205239$ s to $4.155135$ s), bracketed by $O(N)$ ($20.0\times$) from above and
  $O(N\log N)$ ($28.673533\times$) from below; four points cannot separate the two, so we report the
  bracket and not a fitted exponent. Peak memory at $2.3$M particles is **$11794.97$ MB** with the
  interaction list uncapped and **$3780.78$ MB** capped at $2.5$M entries, i.e. inside one 80 GB
  device — a *feasibility* statement, which we do not let stand in for an accuracy statement at that
  scale.
- **Where the opening criterion breaks.** The Barnes–Hut test is a centre-of-mass criterion and says
  nothing about whether a cell's *mass* is well separated. At $\theta=0.70$ it fails outright —
  errors reaching $1.5\times10^{3}$ ($p{=}0$) and $5.1\times10^{8}$ ($p{=}1$) at $N=8{,}000$, and
  $2.3\times10^{2}$/$7.0\times10^{7}$ at $N=32{,}000$ — and **raising the multipole order makes it
  worse**, because a higher-order multipole diverges faster as $r\to0$. We report the breakdown
  rather than trimming the sweep to hide it (Section 5).

## Scope and limitations

We state these in the paper and repeat them here so the committee can weigh the submission
accordingly.

- The exact-force agreement is measured at $N=2{,}000$ and the opening-angle sweep at $N=1{,}000$,
  where the octree is shallow and few far cells are admitted. The $2.3$M result is a
  **memory-and-feasibility** result, not a measured accuracy result at that scale; the gap between
  "fits at $2.3$M" and "is accurate at $2.3$M" is the largest open item in the paper, and we name it
  rather than let proximity in a table imply it.
- The layer-count factor $(1-\beta^{K})/(1-\beta)$ and the absolute constant $C_p$ remain
  **unverified** — $C_p$ is a symbol for "a constant of the mass distribution and the tree", not a
  computable number — so we report **no** bound-versus-measurement ratio. What we verify is the
  bound's functional form in $\theta$ and in the multipole order $p$.
- At $N=2{,}000$ the tree is *slower* than the direct sum ($0.141805$ s against $0.047402$ s); the
  crossover lies above the measured range, and we do not quote a crossover point we have not
  measured. The cached interaction list also means the operator is not adaptive: any change to the
  positions invalidates the tree.
- The principled fix for the $\theta=0.70$ failure is a distance-to-cell rather than a
  distance-to-centre-of-mass criterion; we have not implemented it, and we regard it as a
  correctness fix rather than an improvement.

## Withdrawn experiments

An earlier version of this work trained models to regress per-particle log-density from node
features and reported a comparison against graph baselines. **We withdrew that application
entirely.** Node features were built as $x=[\log(1+\rho),\,\sigma_v]$, where $\rho$ is the
*regression target* and $\sigma_v$ was a global constant broadcast to every node — so the first
feature was bit-identical to the target (maximum absolute difference $0.000\times10^{0}$, Pearson
$r=1.00000000$) and the second carried no information. Every model in that comparison therefore sat
at or near the predict-the-mean floor (held-out MSE $0.031807$), and the differences between them
measured almost nothing. We withdrew the section rather than repair it under time pressure. The
defect is fixed, covered by a regression test, and recorded as item (D1) in Appendix F
(*Disclosed defects and provenance*), with the full number-to-artifact mapping in
`docs/PROVENANCE.md`. **No result in this paper depends on the former node features**: the operator
experiments take only positions and masses as input.

## What to look at

1. **The bound and its verification (Section 3.3 and Section 4.2).** Proposition 3.1 is a
   far-field truncation remainder, and the one structural prediction we can test — the $1/\theta$
   dependence of the consecutive-order error ratio — is tested on the complete operator against a
   brute-force exact force. The derivation, including the explicit factor
   $C_p\lesssim(2p+5)/(1-\theta)$ and why the monopole's leading remainder carries $R^2$ rather than
   $R$, is in Appendix B.
2. **The operator's composition and caching (Section 3.2).** The three-term split
   $a^{\mathrm{phys}}=a^{\mathrm{graph}}+a^{\mathrm{leaf}}+a^{\mathrm{far}}$, of which only the last
   carries truncation error, is what makes the bound tractable and what makes $O(N\log N)$ memory
   possible.
3. **Reproducibility and disclosed defects (Appendices F and G).** Every number is produced by a
   script in the accompanying repository at tag `v1.0-paper`, pinned to a real public CAMELS
   $L25n256$ snapshot (`CV_14`, `snapshot_014`, $z\approx6$, $16.7$M particles subsampled to
   $2.3$M). Appendix F lists the defects we found while assembling the paper, including a wrong
   quadrupole term, two misleading artifact key names, a sweep table transcribed from an earlier
   run, an inert `--seed` control, and the target leak above.

We would be glad to answer any questions.

Sincerely,

The Authors

---

## Appendix: Reviewer materials / attachments

- **Main paper:** `paper.tex` (LaTeX, ICML format) and `PAPER_v2.md` (markdown source).
- **Theory note:** `docs/DERIVATION.md` — the bound's assumptions A1–A3, the derivation of the
  multipole remainder A3, and the closure of Steps 1–4 (mirrors Appendix B).
- **Provenance:** `docs/PROVENANCE.md` — maps every number in the paper to the artifact that
  produced it, including the artifacts behind the withdrawn experiments.
- **Reproduction:** `README.md` (setup + workflow); `docs/REPRODUCTION.md` (step-by-step protocol).
- **Code (`scripts/`)** — script $\rightarrow$ result:
  - `exact_nbody.py` — brute-force exact N-body reference (Table 1: rel $0.019235$, cos
    $0.999815$).
  - `sweep_multipole_order.py` — the $p\times\theta$ error-ratio grid (Table 2) and the
    $\theta=0.70$ breakdown.
  - `benchmark_memory.py` — peak-memory scaling, capped and uncapped (Appendix E).
  - `scaling.py` — forward-pass time versus $N$ (Appendix D) and the opening-angle error curve.
- **Data:** CAMELS IllustrisTNG $L25n256$, realisation `CV_14`, `snapshot_014`. Reader in
  `src/laniakea_hmmp/data/camels.py`; downloader in `scripts/download_camels.py` (public Flatiron
  mirror).
