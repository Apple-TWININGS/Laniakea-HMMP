# Manual literature checks outstanding (for the author, on a campus network)

Written 2026-09-13. Companion to `literature_check_2026-09-12.md`, which did ~100 query formulations
and 60+ full-text reads but could not reach five paywalled or CAPTCHA-locked items. This file says
exactly what to fetch, what question to answer, and where to write the answer.

Two of these need an institutional subscription (IEEE Xplore) or a browser that can solve a CAPTCHA.
Neither was available to the tooling that produced the earlier check, so their contents have **never
been read**. That is a real gap, not a formality: item 1 is by the same group as Neural FMM and is
directly on topic.

## The question, stated once

Our claim, as it now stands in `paper.tex`:

> an explicit per-interaction remainder bound for the **second derivative** of a truncated multipole
> expansion, with per-order constants that are exact rather than fitted, and with the order, the
> size-to-distance ratio and the cell's mass distribution and aspect ratio entering explicitly;
> verified against measured remainders interaction by interaction. **We do not claim priority for the
> existence of a derivative remainder, nor for a truncation bound on a learned hierarchical operator.**

So for each item below, the question is **not** "is this related?" — everything here is related. It is:

> **Does this work state a bound of the form**
> `‖ second-derivative (or higher) error of the truncated operator ‖ ≤ C(order, separation ratio,
> cell geometry) × (moment norm) / r^(power)`**?**
>
> That is: is the bound (a) on a **derivative**, not on the potential or the force; and (b) does its
> constant or its exponent depend **explicitly on the truncation order**?

Yes to both, anywhere in the paper, means the novelty claim must be rewritten before submission.
Anything less narrows the claim but does not remove it.

### What is NOT a collision (but should still be cited if not already)

- A bound on the **potential** or **force** error with explicit order dependence. That is the classical
  line and it is already cited: Dehnen (2002), Salmon & Warren (1994), Grama et al. (2000),
  Cheng et al. (1999, not read), and now Cui & Yang (arXiv:2412.20434, potential, p-adaptive).
- A **learned** operator's approximation bound evaluated at the potential level, a priori. Recorded as
  Neural-HSS and MSNN in the earlier check.
- Empirical convergence curves, percentile error plots, or accuracy-vs-order figures with no stated
  bound. JZ-FMM and jaxFMM are already in this category.
- A priori existence or expression-rate theorems for operator learning.

### The genuine grey zone

A bound on a **learned translation operator's** truncation error. That is adjacent in two ways: it is a
truncation bound, and it is on multipole machinery. It is still not our object — we bound the
second-derivative remainder of the truncated expansion about a cell's centre of mass, not the error of
a learned M2L operator. But if such a bound exists with explicit order dependence it must be cited and
the claim's wording narrowed accordingly. Items 2 and 3 below are exactly where it would be.

## The five items

### 1. CloudNFMM — HIGHEST PRIORITY

- **Where:** OpenReview forum `AZUkoHjSEx` — <https://openreview.net/forum?id=AZUkoHjSEx>
- **Who:** Betcke's group, UCL — the same group as Neural FMM, which the earlier check read in full and
  found to contain **no theorem, lemma or truncation analysis at all**.
- **Why it matters most:** it is the nearest thing to a learned FMM with an error analysis, from the one
  group whose other paper we read closely.
- **Access:** OpenReview is normally open; the earlier automated fetch hit a CAPTCHA. A browser should
  manage it. The PDF is usually available from the forum.
- **Answer:** Do they derive a truncation bound? On what quantity — potential, force, or a derivative?
  Is the order dependence explicit? Do they use a *bound* or only report measured error?

### 2. Learned MLFMA translation operator — IEEE

- **Where:** IEEE Xplore document **10966730** —
  <https://ieeexplore.ieee.org/abstract/document/10966730> (2025)
- **Title:** "Optimizing Translation Operator Calculation in MLFMA Based on Neural Network Integration"
- **Why:** a *learned* multipole translation operator. If anyone has bounded a learned translation
  operator's truncation error, it is plausibly here.
- **Access:** IEEE Xplore, institutional subscription required. This is the item the earlier check
  could not reach at all.
- **Answer:** as above, plus: is the learned operator's error bounded, or is the network only used to
  *compute* the translation faster while the error stays classical?

### 3. Deep-learning MLFMA

- **Title:** "A Fast Computing Technology of Three-dimensional MLFMA Based on Deep Learning"
- **Where:** no stable identifier was recorded — find it by title.
- **Answer:** same question. Expect this to be an acceleration paper with no bound; confirm that.

### 4. Boullé & Townsend — arXiv, readable without a subscription

- **Where:** <https://arxiv.org/abs/2312.14688>
- **Why:** an indexed snippet reportedly reads "the Green's function can be well approximated by a
  bandlimited kernel and that the approximation error bound i[s]…". Worth checking whether the
  multipole / MGNO section states a bound for multipole-style operators.
- **Access:** open — **this one can be checked immediately, no library needed.**
- **Answer:** does the bound apply to a multipole operator's truncation, or to a bandlimited-kernel
  approximation? On the potential or a derivative?

### 5. Neural Shape Operator Surrogates — Expression Rate Bounds

- **Where:** Semantic Scholar record only; find by title.
- **Note:** "expression rate bounds" are a priori approximation theory — expected **not** to be a
  collision, but it was never opened, so it should not be assumed either.
- **Answer:** is the bound a priori on approximation capacity, or a posteriori on a truncation term?

## Searches worth running on an authenticated network

The earlier check's tooling was rate-limited by arXiv's API and Semantic Scholar. With a normal browser
these should work:

- Google Scholar / ADS: `multipole expansion derivative error bound Hessian`
- `treecode gradient error bound truncation`
- `fast multipole method second derivative error analysis`
- `learned translation operator truncation error bound`
- `a posteriori truncation bound hierarchical operator`
- ADS full-text search: `abs:"error bound" AND abs:"multipole" AND abs:"derivative"`

## Recording the result

Append to this file, one block per item, in this shape — the point is that the answer is a verdict
against the criterion above, not an impression:

```
### N. <short name>
- Fetched: <date>  via <route>
- Bound stated?  yes / no
- Quantity bounded:  potential / force / first derivative / second derivative / other: <what>
- Explicit order dependence?  yes / no — <quote the constant or exponent if yes>
- Verdict:  COLLISION / narrows the claim / not a collision
- If not "not a collision": the sentence in paper.tex that must change: <quote it>
```

When the answers are in, the places to update are:

- `paper.tex` — the novelty paragraph, and the D7 sentence in `docs/PROVENANCE.md`
- `docs/PROVENANCE.md` §D7, which currently records the access failure
- `docs/literature_check_2026-09-12.md` — its A5 list, so the gap is visibly closed
- the bibliography, if anything new must be cited

## What would actually change the paper

Only one outcome does: a paper that bounds a **second (or higher) derivative** remainder with
**explicit order dependence**. In that case the honest move is to cite it and re-state the
contribution as the *exact constants, the centre-of-mass-versus-size geometry, and the validation
campaign*, which is the narrower claim the paper already disclaims priority around. Nothing in the
measurement work would be invalidated — the bounds, the zero-violation verification at 2.3M and
16.7M, the sampling error bar and the disclosed defects all stand on their own evidence.

---

# Verdicts, 2026-09-13

## 1. CloudNFMM — NOT A COLLISION  ✅ (highest-priority item, now closed)

- **Fetched:** 2026-09-13, PDF supplied by the author (the automated fetch had been CAPTCHA-locked).
  *CloudNFMM: A Hybrid Hierarchical and Local Neural Operator Inspired by the Fast Multipole Method*,
  under review as a conference paper at ICLR 2026 (double-blind).
- **Bound stated?** **No.**
- **Quantity bounded:** none. The paper contains **no error bound of any kind**.
- **Explicit order dependence?** No — there is no bound to depend on anything.
- **Verdict: not a collision.**

Evidence, from a text extraction that was first validated for quality. The title line comes out as
`CLOUDNFMM: A HYBRID HIERARCHICAL AND LOCAL NEURAL OPERATOR INSPIRED BY THE FAST MULTIPOLE METHOD` and
the body is clean prose (339 words on page 1), so the extraction is sound. Counts over all 19 pages:

| probe | count |
|---|---|
| `bound` (the bare substring, which also catches "bounds", "bounded", "boundary") | **0** |
| `truncat` | **0** |
| `convergen` | **0** |
| `Hessian` | 0 |
| `guarantee` | 0 |
| `theoretical` | 0 |
| `rigorous` | 0 |
| `proof` | 0 |
| `accuracy` | 0 |
| `approximation error` | 0 |
| `multipole` | 13 |
| `translation operator` | 5 |
| `derivative` | 3, all incidental ("the derivation of the FMM, refer to Martinsson (2019)"; "to derive the kernel"; "linear maps which are derived from the translation function") |

Zero occurrences of the bare substring `bound` in a 19-page numerical paper is not a plausible
property of a paper; it is what made the first probe suspicious. It was checked by re-extracting with a
second engine (`pypdfium2`) and by counting directly on the extracted file, and it holds. Section
structure confirms it: 1 Introduction, 2 Background, 3 Method, 4 Numerical Experiments, 5 Conclusion,
plus appendices A–E — **there is no theory section.**

So the closest and most dangerous candidate is a neural architecture paper with no truncation
analysis, no bound, and no treatment of derivatives. This is exactly the pattern the earlier check
found in Neural FMM from the same group. **The novelty claim survives its highest-risk test.**

## 4. Boullé & Townsend, arXiv:2312.14688 — NOT A COLLISION  ✅

- **Fetched:** 2026-09-13 (open access; no subscription needed).
  *A Mathematical Guide to Operator Learning*, N. Boullé and A. Townsend, 45 pages.
- **Bound stated?** Yes, several — but not on our object.
- **Quantity bounded:** the approximation of a **target operator** by a neural operator
  (DeepONet / FNO), i.e. a priori approximation theory. Also a bound on approximating a Green's
  function by a **bandlimited kernel** `Gr`.
- **Explicit order dependence?** Not in the multipole sense — the "truncation" that appears is the
  DeepONet **trunk** network and the FNO **Fourier-mode** truncation (`kmax`), not the order of a
  multipole expansion.
- **Verdict: not a collision.**

Probe counts (extraction verified clean, 45 pages): `theorem|lemma` 28, `convergen` 22,
`approximation` 77, `bound` 39, `truncation` 6, `error bound` 5, `derivative` 4, `gradient` 3,
**`Hessian` 0, `second derivative` 0, `translation operator` 0**.

The bandlimited-kernel passage, in full, since it was the reason this item was on the list:

> … This implies that the Green's function can be well approximated by a bandlimited kernel `Gr` and
> that the approximation error bound improves in high dimensions.

That is a bound on a **kernel approximation**, obtained by an integral estimate, and it is not a bound
on a truncated multipole expansion's remainder, let alone on its second derivative.

**Citation value:** it is a survey of operator-learning theory. It would be at home in a
machine-learning framing of this work; for the astronomy submission it is at most a peripheral
reference, since the paper no longer claims a learned-operator contribution.

## 2. Learned MLFMA translation operator, IEEE 10966730 — NOT A COLLISION  ✅

- **Fetched:** 2026-09-13, PDF supplied by the author. *Optimizing Translation Operator Calculation in
  MLFMA Based on Neural Network Integration*, Wushu Wan, Peng Hou, Xifeng Pu (Xidian University),
  DOI `10.1109/IMWS-AMP62793.2024.10966730` — **this is IEEE document 10966730**, so the item is read
  from its version of record, not a manuscript.
- **Bound stated?** **No.**
- **Quantity bounded:** none. There is no error bound in the paper of any kind.
- **Explicit order dependence?** No — the truncation order `L` appears only as one of the network's
  three **input features**.
- **Verdict: not a collision.**

**This was the item that mattered**, because it is the grey zone itself: a *learned* multipole
translation operator. Extraction verified clean (3 pages, 5,440 / 3,541 / 5,262 chars per page, no
near-empty page, 481 words on page 1). Counts over the whole paper:

| probe | count |
|---|---|
| `bound` (bare substring, also catches "bounds", "bounded", "boundary") | **0** |
| `error bound` | **0** |
| `derivative` | **0** |
| `Hessian`, `second derivative` | 0 |
| `convergen` | **0** |
| `a posteriori` | **0** |
| `truncat` | 3 |
| `theorem\|lemma\|proposition` | 1 |
| `translation operator` | 15 |
| `neural network` | 13 |

Every one of the three `truncat` hits is either the definition of the expansion order — "`L` is called
truncation or the multipole expansion order" — or that order being fed to the network: "the input
consists of only three features (distance, angle, and truncation)". The single `theorem` is the
**addition theorem** for the scalar Green's function, eq. (1) — the identity MLFMA is built on, not a
statement about its error. The three `error` hits are a generic neural-network primer ("a loss
function, which measures the prediction error") and a bibliography entry ("Learning internal
representations by error propagation"); there is no measured error figure in the paper at all.

The paper's evidence for its own approximation is qualitative: the RBFNN (3 inputs, 1,000 hidden
nodes, 2 outputs, lr 0.008, 1,500 epochs, lr ×0.85 per 100 epochs) is validated by *"the two curves are
almost identical, which validates the feasibility of calculating the translation operators"*. A learned
translation operator with no truncation analysis and no bound closes the highest-risk candidate class
against a document of record.

## 3. Deep-learning MLFMA (PIERS 2024) — NOT A COLLISION  ✅

- **Fetched:** 2026-09-13, PDF supplied by the author. *A Fast Computing Technology of
  Three-dimensional Multilevel Fast Multipole Algorithm Based on Deep Learning*, Zelin Xia, Jinbo Liu,
  Zengrui Li, Jiming Song (Communication University of China; Iowa State University),
  `2024 Photonics & Electromagnetics Research Symposium, Chengdu`, DOI
  `10.1109/PIERS62282.2024.10618348`. The DOI resolves, so this too is a version of record.
  ("PhotonIcs" in the header is the proceedings' own typography.)
- **Bound stated?** **No.**
- **Quantity bounded:** none. Accuracy is measured, never bounded.
- **Explicit order dependence?** No — the truncation parameter enters twice and neither is an error
  statement: once as an input feature / per-level embedding, and once as a **cost** scaling —
  `L ~ O(N^{0.5})` giving translation-matrix cost `O(N^{1.5})`. Cost complexity, not error.
- **Verdict: not a collision.**

Probe counts over 7 pages (4,869 / 4,402 / 2,311 / 2,061 / 3,262 / 2,690 / 3,538 chars, 430 words on
page 1): `bound` **0**, `error bound` **0**, `derivative` **0**, `Hessian` 0,
`theorem|lemma|proposition` **0**, `convergen` **0**, `a posteriori` **0**,
`guarantee|theoretical|rigorous` **0**, `accuracy` 6, `truncat` 4.

All four `truncat` hits are the parameter `L` as an input or a cost exponent, e.g. "`L_L` denotes the
truncation parameter" and the `O(N^{0.5})` scaling above. Everything reported is measured: RRMSE
`3.9e-3` for the RCS curve, fitting `MSE 4.1e-6`, computation time 13.3% of MLFMA, CPU 36.3%, storage
reduction >50%. The paper's own framing is a cost story — "a reduction in calculation time exceeding
80%".

Architecturally it is more interesting than item 2: an embedding layer lets it train all interaction
levels at once (its example uses truncation parameters 41-22-12-7-5 from the second to the finest of
six levels), so order dependence is *designed into the network*. It is still never analysed: the order
is a coordinate the network is trained over, not a parameter any constant depends on.

## 5. Neural Shape Operator Surrogates — Expression Rate Bounds — NOT A COLLISION  ✅

- **Fetched:** 2026-09-13, PDF supplied by the author. Helmut Harbrecht and Christoph Schwab,
  *Neural Shape Operator Surrogates — Expression Rate Bounds*, 28 pages.
- **Bound stated?** Yes, many — a priori expression-rate and generalization bounds, uniform over the
  family of admissible shapes. **Not on our object.**
- **Quantity bounded:** the approximation of the **shape-to-solution map** by neural and spectral
  operator surrogates, in terms of the number of parameters `N`; plus worst-case error for spectral
  (polynomial) surrogates `D∘pN∘E`. It also bounds **parametric** derivatives of the solution —
  Thm 2.4 (derivatives of `u` with respect to the shape parameter satisfy a growth bound for some
  `ρ > 0`) and Thm 2.9 (growth bounds on derivatives of `u_y`, `p_y` for Navier–Stokes / Stokes,
  quoted from [8, Thm 2] and [11]).
- **Explicit order dependence?** Not in our sense. What carries an explicit index is the **parameter
  multi-index** `α` (parametric holomorphy, factorial-type growth) and the **parameter count** `N`.
  There is no expansion order, no separation ratio, no tree, no near/far split.
- **Verdict: not a collision.**

Probe counts (28 pages, ~2,900 chars/page, all pages yielding text): `bound` 80, `error bound` 6,
`theorem|lemma|proposition|proof` 47, `convergen` 5, `derivative` 5, `rate` 28, **`multipole` 0**,
**`Hessian` 0**, **`H-matrix|HSS|rank` 0**, `truncat` **1**.

The decisive facts are the two zeros and the single `truncat`:

- **`multipole` never appears** in 28 pages. A multipole-expansion truncation bound cannot be hiding
  in a paper that does not use the word.
- The one `truncat` hit is the truncation of the **parameter vector**, not of an expansion: "the
  composition is again understood as truncating the output of `E` after the first `n` parameters".
- The `hierarch`-family probe returns 3 hits and all three are beside the point: multiresolution
  analyses and Riesz bases realised "via multi-level algorithms such as the so-called BPX
  preconditioner" (an approximation-theory sense of *hierarchy*), the parameter truncation above, and a
  **bibliography entry** (Davydov & Stevenson, *Hierarchical Riesz bases for H^s*).

**Honest caveat, because this is the nearest of the three.** The criterion has two halves and item 5
satisfies a *structural analogue* of one of them: it does bound the error of a **truncated spectral
expansion** with explicit dependence on the retained index, and it does bound derivatives. What it
never does is bound the derivative of a **truncation remainder** of a hierarchical interaction
operator. Its error axis is parameter count and its object is a solution operator, not an interaction
kernel. So it is filed with Neural-HSS, MSNN and Boullé & Townsend as a further instance of the a
priori operator-learning pole that the claim already brackets — the same widening recorded under
"a priori existence or expression-rate theorems for operator learning" above, now populated by a paper
actually read rather than inferred from its title.

**Citation value:** machine-learning framing only. The ApJS submission makes no learned-operator
contribution, so this changes no bibliography entry and no sentence of `paper.tex`.

## 6. Cheng, Greengard & Rokhlin (1999) — NOT A COLLISION ✅ **this is the one that closed D7**

- **Fetched:** 2026-09-13, PDF supplied by the author after the review round.
  H. Cheng, L. Greengard, V. Rokhlin, *A Fast Adaptive Multipole Algorithm in Three Dimensions*,
  `Journal of Computational Physics` **155**(2), 468–498, DOI `10.1006/jcph.1999.6355`. 31 pages.
- **Bound stated?** Yes — four of them, and a fifth translation result.
- **Quantity bounded:** **the potential Φ, in every case.**
- **Explicit order dependence?** Yes, and it is `p+1` in every remainder.
- **Verdict: not a collision — it is the item D7 named as the most likely collision, and it is not one.**

This is the document the paper used to point at with "we could not obtain it". The paper named it
because it is the classical FMM error analysis and therefore the most plausible place a pre-existing
**derivative** remainder could hide. Read, it turns out to bound the potential and nothing else:

| result | remainder | bounds |
|---|---|---|
| Thm 2.1 (multipole expansion), eq. (7) | $\bigl(\sum_i\|q_i\|/(r-a)\bigr)(a/r)^{p+1}$ | Φ |
| Thm 2.2 (local expansion), eq. (10) | $\bigl(\sum_i\|q_i\|/(a-r)\bigr)(r/a)^{p+1}$ | Φ |
| Thm 2.3 (multipole translation), eq. (15) | $\bigl(\sum_i\|q_i\|/(r-(a+\rho))\bigr)((a+\rho)/r)^{p+1}$ | Φ |
| Thm 2.4 (multipole→local), eq. (18) | $\bigl(\sum_i\|q_i\|/(ca-a)\bigr)(1/c)^{p+1}$ | Φ |
| Observation 3.4 (plane-wave repr.), eq. (41) | $\lvert\Phi-\Phi_\varepsilon\rvert<A\varepsilon$ | Φ |
| Thms 2.6, 2.7 (rotations) | — | **exact identities, no remainder** |
| Tables I–XIII error column, eq. (57) | $L_2$ error in Φ | measured, not bounded |

Exhaustive counts, both extraction engines, all pages yielding text (~67.8k characters, no page under
967 characters): `derivative` **0**, `gradient` **0**, `Hessian` **0**, `second derivative` **0**,
`error bound` **0**, `error analysis` **0**, `remainder` **0**, `convergence` **0**. All 14
occurrences of `error` are inside the timing tables; all 4 of `bound` are the word *boundary*; the one
occurrence of `force` is Barnes & Hut's title in the reference list. **The paper has no error-analysis
section at all** — its theory is the four remainder theorems plus the rotation identities.

### Two corrections to how this result was first relayed to us

Both would have introduced an error if written into the paper verbatim.

1. **Their `a` is not a different kind of length from ours.** In Theorem 2.1, `a` is the radius of a
   sphere *about the expansion centre* containing the sources. When that centre is the centre of mass
   — which is where ours is — such a sphere has radius exactly `max_b|y_b|`, the `a` of our
   `eq:cellbound`. Describing theirs as a "bounding-sphere radius" and ours as a
   "centre-of-mass-to-farthest-particle distance" describes one quantity twice. **This makes the
   geometry claim stronger, not weaker**, because it removes the easy objection that we had merely
   renamed their parameter: the distinction is that the *acceptance criterion* is set by the cell's
   geometric size `R` while the bound is set by `a`, and `a/R` reaches `√3`. Their theorem never
   connects `a` to an acceptance criterion, so it cannot see that gap at all.

2. **Their remainder does not "differentiate twice" into ours.** The shape is right — one power of
   `t` and one of `1/r` per derivative — but the object does not follow by reusing their inequality:
   our expansion is about the centre of mass, so the dipole vanishes identically and the lowest
   omitted order is fixed rather than free; and `paper.tex` already states (line 1018) that the naive
   one-order-per-derivative extension of a *force* remainder **diverges** as θ→0 at `p=0`. Writing
   "differentiating their bound twice gives ours" would have contradicted the paper's own §5.

What was added instead, in `appendices.tex` (Appendix C, opening) and `paper.tex` (§3.3): a term-by-term
comparison with the five remainder statements, the observation that the basis differs (spherical
harmonics + plane waves versus Legendre + direct differentiation, so the constants are not directly
comparable), and the dipole point — their `M_n^m` are general with `M_1^m ≠ 0`, ours vanish at the
dipole, which is why the classical one-power-per-order intuition does not transfer.

## All six items are now closed

| # | Work | Route | Bound? | Verdict |
|---|---|---|---|---|
| 1 | CloudNFMM | PDF (author) | no | not a collision |
| 2 | Optimizing Translation Operator Calculation in MLFMA | `10.1109/IMWS-AMP62793.2024.10966730` | no | not a collision |
| 3 | Fast Computing Technology of 3-D MLFMA | `10.1109/PIERS62282.2024.10618348` | no | not a collision |
| 4 | Boullé & Townsend, arXiv:2312.14688 | open access | yes | not a collision |
| 5 | Neural Shape Operator Surrogates | PDF (author) | yes, a priori | not a collision |
| 6 | Cheng, Greengard & Rokhlin (1999) | `10.1006/jcph.1999.6355` | yes, on Φ only | **not a collision; closes D7** |

The novelty wording in `paper.tex` **does not narrow**: nothing read here bounds a derivative with an
order-dependent constant, and the item the paper itself named as the most likely collision is now read
and shown to bound the potential only. The paper no longer points at an unread literature gap. The
highest-risk candidate class — a *learned* translation operator, items 2 and 3 — is closed against two
versions of record, and item 6 is closed against the version of record of the classical line itself.

Recorded in `docs/PROVENANCE.md` §4d, which is what `appendices.tex` D7 now points at; D7 previously
pointed at a §D7 of `docs/PROVENANCE.md` that has never existed, which is why it read as a dangling
pointer. `docs/literature_check_2026-09-12.md` items A5 are marked closed.

**Extraction provenance.** Every count above was taken only after validating the extraction:
per-page character counts (to catch a page that yielded nothing), a page-1 word count, and a printed
prose sample. `pypdfium2` beat `pypdf` on all three files and was used; on item 6 both engines were
run and agreed on the page count, and the two engines' character totals differed by 4% with identical
decisions on every probe. This is the same guard as item 1, and it is the reason a count of zero is
reported as a finding rather than as a failure: an extractor that glues words or drops glyph runs
produces a zero that is indistinguishable from a clean answer, which is exactly how the citation
checker in §4b of `PROVENANCE.md` failed.
