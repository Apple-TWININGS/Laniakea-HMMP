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
