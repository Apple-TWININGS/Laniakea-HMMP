# Errata: formulas and internal contradictions in `paper.tex`

*Written 2026-09-13. Scope: a formula-level audit of the submitted manuscript, prompted by the
question "are the formulas in the paper wrong?". Every item below was checked against the code in
this repository, not against prose. Status is `FIXED` (edited in this session) or `OPEN`.*

Read beside `PROVENANCE.md` (number → artifact map) and `docs/DEFECT_D8_cell_centres.md`.

---

## F1 — the opening criterion was stated backwards, in two places `FIXED`

**Where.** §Method, "Barnes–Hut tree": *"the cell is \emph{opened} (split) iff $R/r<\theta$; otherwise
it is a far cell."* Repeated in Proposition 3.1: *"a cell is opened iff $R/r<\theta$"*.

**Why it is wrong.** `src/laniakea_hmmp/models/barnes_hut.py:427` computes

```python
opening = (cell_size[cell] / d_eff) < theta      # (M,)
# Far field: keep cells that open.
```

so a cell enters the **far field** when `size/dist < theta`, and a leaf is direct-summed when
`size/dist >= theta`. The local variable is named `opening` but it means *admitted*; the paper copied
the name and inverted the physics. Barnes–Hut accepts a small/far cell and splits a large/close one.

**It also contradicted the paper itself.** Appendix `app:proof` A3 states the condition correctly
(`r_{ic} > R_c/\theta`), as does Step 1 of the proof and §sec:protocol. Two statements of the
definition said the opposite of three uses of it.

**Fix.** Both definitional sentences now read "accepted into the far field iff $R/r<\theta$;
otherwise opened". §sec:protocol already had it right.

---

## F2 — the explicit constant $C_p$ in A3 is not an upper bound `FIXED`

**Where.** Appendix, "Derivation of A3": *"bounding the resulting geometric series by its first term
times $1/(1-\theta)$"*, giving $C_p\lesssim(2p+5)/(1-\theta)$.

**Why it is wrong.** The series is $\sum_{n\ge N}(2n+1)t^n$ with $N=p+2$, and its coefficients
$(2n+1)$ **increase** with $n$. Bounding it by the first term times $\sum t^n$ requires
$(2n+1)\le(2N+1)$ for all $n\ge N$, which is false. The correct sum is

$$\sum_{n\ge N}(2n+1)t^{n}=\frac{t^{N}}{1-t}\Big[(2N+1)+\frac{2t}{1-t}\Big],
\qquad\text{so}\qquad
C_p\lesssim\frac{2p+5}{1-\theta}+\frac{2\theta}{(1-\theta)^{2}}.$$

At $\theta=0.5$, $p=0$ the stated value is $10$ and the correct one is $14$. The pole is second
order, not first. The constant is also improvable from $2n+1$ to the exact value (below), so F2 is a
bound-correctness error rather than a tightness issue.

---

## F3 — a bound's constant was compared against a measured aggregate `FIXED`

**Where.** §sec:order: *"the constant it has to reproduce is $\approx1.8$, not $1/2$ and not the naive
$(p{+}1)(p{+}2)$ extrapolation."*

**Why it is wrong.** $1.8$ is the measured **aggregate** ratio of complete-operator errors over
admitted cells. A bound's constant is an upper bound and is not required to equal any measured
average; comparing the two conflates the two objects. Worse, the rejection of the
$(p{+}1)(p{+}2)$ structure is backwards: the exact second-derivative constant derived in this session
is

$$\Lambda_l=(2l+1)\sqrt{(l+1)(l+2)(2l+3)},$$

so the $(l{+}1)(l{+}2)$ factor **is** the right structure, and the predicted ratio of bound constants
between $p{=}0$ and $p{=}1$ is $(3\cdot4)/(4\cdot5)=0.6$ — i.e. close to the "$1/2$" that the sentence
explicitly rejects. The measured $1.774$ sitting $\approx3\times$ **above** the bound is exactly what a
valid bound looks like (the force column shows the same $3.3\times$ looseness).

**Fix.** The passage now distinguishes the bound-constant ratio ($0.6$, from the lemmas) from the
measured aggregate ($1.774$) and states that the gap is the bound's looseness.

---

## F4 — two different $\theta$-powers for the same quantity, neither labelled `FIXED`

**Where.** §sec:order: *"the measured $\theta$-power of the leading error is $2.98$ for the force and
$3.39$ for the tidal tensor against the classical $3.0$."* Appendix (D6): *"the leading error's
$\theta$-power is $3.56$ (force: $3.23$)."*

**Why it is wrong.** `PROVENANCE.md` records both pairs as coming from the *same* artifact:
`2.98/3.39` is `theta_power_abs_*` and `3.23/3.56` is `theta_power_rel_*`. The manuscript quoted one
pair in each place and never said which normalisation either was, so the two passages read as a
contradiction. Separately, "the classical $3.0$" has no source anywhere in the paper or the
repository: the derivation here gives a per-cell remainder of order $\theta^{p+2}$, i.e. $\theta^2$
at $p=0$, so there is no "$3.0$" for it to be compared against.

**Fix.** §sec:order now labels the pairs (absolute vs relative) and states that neither is the
bound's own $\theta^{p+2}$. The provenance of "classical $3.0$" is unresolved and should either be
sourced or deleted — see `OPEN-1`.

---

## F5 — the E3 appendix still reported the withdrawn pre-D8 collapse `FIXED`

**Where.** Appendix `app:diff`, "Measured gradient error through the operator".

**Why it is wrong.** It said the amplification was *"below one in every configuration at
$\theta\le0.60$, maximum $0.714$"* and that *"at $\theta=0.70$ the centre-of-mass acceptance test
breaks that guarantee: the gradient error reaches $\infty$ and the direction cosine reaches
$0.000000$ on a third of the seeds"*, plus an equal-mass control "reproducing the pattern". None of
that survives defect D8. The main text (§sec:vjp, Table `tab:vjp`) had already been updated to the
post-D8 measurement — **no failures in 12 seeds at $\theta=0.70$, amplification at most $0.775$,
$\cos\ge0.99999$** — so the paper asserted both versions of the same experiment. A referee reading
the appendix and the main text side by side would have found the contradiction immediately.

**Fix.** The appendix now reports the post-D8 numbers, keeps the withdrawal explicit and attributes
it to D8, and states the diagnostic lesson. The $\theta=0.70$ "breakdown" narrative is gone from the
paper; the reproducibility appendix no longer lists it as a contribution.

---

## F6 — the first version of the new second-derivative constant was not a bound `FIXED`

**Recorded because it is the same defect class as F2**, and because it was found by measurement
rather than by inspection, which is the point.

The first draft of Appendix `app:secondorder` used
$|\nabla^2h_l|_F\le\sqrt{3/2}(l+1)(l+2)r^{-(l+3)}\sup|F_l|$. That constant is the maximum over the
**zonal** harmonic $F_l=P_l(\hat x\cdot\hat y)$ only. It is not the operator norm on general degree-$l$
harmonics, and the correct constant is larger by a factor that grows with $l$. Measured on controlled
single cells, the resulting "bound" came out **$0.60$–$0.74\times$ the measured remainder** — a lower
bound in disguise, i.e. not a bound at all, and therefore worse than the loose bound it replaced.

The correct constants, derived here from the coincident-point reproducing kernel and verified to
$2.8\times10^{-7}$ by finite differences for $l\le12$:

$$\mu_l=(2l+1)\sqrt{l+1},\qquad \Lambda_l=(2l+1)\sqrt{(l+1)(l+2)(2l+3)} .$$

The invalid form is retained in `scripts/error_law_bound.py` as `bound_hess_zonal_invalid` and
reported in the paper's Table `tab:secondorder` in a column explicitly labelled as not a bound,
so that the failure stays on the record rather than being quietly deleted.

---

## OPEN-1 — provenance of "classical 3.0" `OPEN`

The $\theta$-power reference value $3.0$ appears in `docs/PROVENANCE.md`, in the row that gives the
measured powers for the force and the tidal tensor, where it is labelled "(classical `3.0`)", with no
derivation and no citation. **It no longer appears in the paper**: `paper.tex` §sec:order now reports
only the measured powers ($2.98$/$3.39$ absolute, $3.23$/$3.56$ relative) and explicitly says neither
pair is the bound's own $\theta^{p+2}$, so what remains is a *repository-level* provenance gap rather
than a manuscript one. Either a source must be produced or the label dropped. Not fatal, but it is the
one number in the error discussion that has no chain.

## OPEN-2 — `a_c` vs `R_c` is now explicit but not yet folded back into A3's statement `OPEN`

A3 bounds the remainder using the cell's geometric size $R_c$, but the expansion is about the
**centre of mass**, so the length that enters the remainder is $a_c=\max_b|y_b|$ — the distance from
the COM to the farthest particle. `Appendix app:secondorder` states the dilation
$(a_c/R_c)^{l_{\min}}$ explicitly (measured $0.693$–$0.837$ for uniform cells, up to $\sqrt3=1.732$
for a corner-concentrated one). A3 itself still writes $R_c$ without the caveat. Low risk, but the
two appendices should use one notation.
