# HANDOFF — Laniakea-HMMP

> **§0–§10 below are a 2026-09-12 snapshot and are stale in several load-bearing places.**
> Read the 2026-09-13 addendum immediately below **first**. The retraction record (§2, R1–R6) and the
> literature verdict (§4) are still current; where anything else conflicts, the addendum wins.

Everything a fresh session needs to continue without the previous conversation. Read this file first,
then `docs/PROVENANCE.md` (the number → artifact map, and now the largest live record),
`docs/VENUE_DECISION.md`, `docs/ERRATA_FORMULAS.md`, and
`literature_check_learned_multipole_bounds.md` in the **workspace root**.

---

## Addendum — the 2026-09-13 wave (read before §0)

| what changed | live record |
|---|---|
| **Venue decided: ApJS + an arXiv preprint** (astro-ph.IM, cross-list cs.LG). **Not ICML.** One paper only; the ICML-format build is kept as a *format* and excluded from the public repository. | `docs/VENUE_DECISION.md` |
| **Title changed** to *Differentiable Barnes--Hut Gravity: A Provable Second-Derivative Error Bound, and Its Validation at 16.7 Million Particles* | `paper.tex` |
| **Route B succeeded.** The paper now claims a *derived* per-interaction remainder bound for the **second** derivative — Dehnen-shaped but one derivative higher — with **exact**, not fitted, per-order constants. §0 below still describes route B as open. | `paper.tex` §`sec:order`, `docs/DERIVATION.md` |
| **Scale extended to 16.7M particles**, the paper's title scale; the bound is verified there and at 2.3M. | `docs/provenance/artifacts/bound_f64_com_16M7.json` |
| **Defect D8** — the octree's recorded cell centres were **offset by a full cell side**. Correcting it is worth **11–23×** in accuracy at fixed $\theta$ and costs nothing. | `docs/DEFECT_D8_cell_centres.md` |
| **Defect D1c** — the withdrawn density task is *circular*, not merely leaky: the target is a deterministic function of the particles' positions, so the Bayes-optimal MSE is **0**, not the ~0.032 mean floor the comparison used. A position-only kNN smoother reaches `2.6e-4`, `58×` better than the best operator run. | `docs/PROVENANCE.md` §3.0b |
| **D7 CLOSED** — Cheng–Greengard–Rokhlin (1999), the one document the paper named as its live gap, was **read**; it bounds the potential only (Theorems 2.1–2.5), with zero occurrences of `derivative`, `gradient` or `Hessian` across 31 pages. | `docs/PROVENANCE.md` §4d |
| **E3 (VJP / adjoint) RUN.** In the valid regime the VJP **contracts** rather than amplifies (max amplification `0.714`), so the paper's per-node tidal error is a *conservative* statement about the gradient — the direction that favours the paper. $\theta=0.70$ with the centre-of-mass criterion blows up **silently** in 5 of 15 seeds; the distance-to-cell criterion removes it entirely. | `docs/PROVENANCE.md` §E3 |
| **Artifact provenance enforced.** `outputs/` is gitignored, so three headline numbers were real but impossible to check. Every quoted number now has a committed artifact and `scripts/audit_table_sources.py` reports **12 of 12**. Re-run it after any table edit. | `docs/provenance/artifacts/MANIFEST.md` |

### Correction to §5 and to `NEXT_DIRECTIONS_COSMOLOGY.md`

Both still quote the **unmatched two-run probe** (`GT 0.025726` vs `HMMP 0.027378`) as the leak-free
control. A **matched** control now exists — five seeds, with epochs, hidden width, depth and
`max_interactions` held equal (`docs/provenance/leakfree_control/`). Its verdict is a **null result**:

| seed | HMMP | graph transformer | winner |
|---|---|---|---|
| 0 | **0.030101** | 0.030553 | HMMP |
| 1 | 0.029760 | **0.028212** | GT |
| 2 | 0.029005 | **0.025557** | GT |
| 3 | 0.030741 | **0.029973** | GT |
| 4 | **0.030196** | 0.031917 | HMMP |

The graph transformer takes 3 of 5 and a slightly lower mean (`0.029242` vs `0.029961`), but its
across-seed spread is **3.8× larger** (sd `0.00245` vs `0.00065`) and a Welch test gives `t≈0.63`,
`p≈0.56` — **not significant**. Two of the five baselines in the same run are unusable (`graphsage`
sits at `32.2` from epoch 1 and `uvnet3d` at `0.49`: neither predicts even the mean), so the matched
comparison is really HMMP vs GT, and it is a **tie**. At 500K and 1M, HMMP wins the MSE in **6 of 6**
by 1.15–1.16× while GT wins the **power spectrum** by 5–12× — **no configuration wins both**. That is
why the density application stays withdrawn, and it is a stronger reason than the leak alone.
`docs/PROVENANCE.md` §3.0 already carries the correct reading; only the two files above are stale.

### Defect found 2026-09-15: the appendix running head printed an undefined reference

`appendices.tex` had `\section{Proof of Proposition~\ref{prop:bound}}`. AASTeX upper-cases a section
title into the running head, and TeX's `\uppercase` changes the case of character tokens **inside
braces** as well — so the head looked up `PROP:BOUND`, for which there is no `\label`. LaTeX warned
`Reference 'PROP:BOUND' on page 18 undefined`, and every use of the upper-cased form resolved to `??`.
Fixed with a robust wrapper, `\DeclareRobustCommand{\Propref}{\ref{prop:bound}}`, defined in **both**
`paper.tex` and `scripts/make_icml_version.py` (appendices.tex is shared, so the derived build needs
it too). Both builds now compile with **0 undefined references**.

**Why every checker said it was clean.** `scripts/_check_tex.py`'s ref/label scan compares
`\ref{...}` against `\label{...}` **in the source only**, so it structurally cannot see a label key
mangled at TeX time. Three documents — `PROVENANCE.md:887`, `HANDOFF.md:257`,
`GPU_RERUN_CHECKLIST.md:14` — assert "no undefined references" on exactly that basis, and all three
were wrong. **The compiled log is the only authority**: after any edit touching a `\ref`, `\label`,
`\section` or caption, grep `paper.log` for `undefined`. `_check_tex.py` now reads the log itself,
refuses to report a log older than its sources, and strips TeX comments before counting.

### Defect found 2026-09-15: four tests could never pass, in the configuration that ran them

`tests/test_camels_adapter.py` had

```python
h5py = pytest.importorskip("h5py", reason="needs the [all] extra")
pytest.importorskip("hdf5plugin", reason="needs the [all] extra")   # return value discarded
```

`pytest.importorskip` imports the module and returns it but does **not** bind it into the caller's
namespace, so the bare `hdf5plugin` used three lines later raised `NameError`. The failure was
invisible in precisely the configuration the comment above it optimises for: with `hdf5plugin`
absent the module *skips*, so the suite reads green and these four tests silently never execute;
only a reader who installed the full `[all]` extra sees them fail, and the traceback blames the
environment. This is the project's recurring shape — a check whose failure reads as success —
and it is the reason the skipped-suite idiom needs the assignment spelled out. Fixed by binding the
result; the suite is **85 passed** with `hdf5plugin` installed.

**Two checker blind spots closed in the same round**, both found by this defect rather than by
reasoning: `_check_tex.py` and `_paper_integrity.py` both regex raw source, so a `\ref` written
inside a **comment** was counted as a real reference — a comment in `paper.tex` that *documents* the
`PROP:BOUND` bug was itself reported as a dangling reference. `_check_tex.py` now strips comments
(and `paper.tex:13`'s commented `\begin{abstract}` had been inflating the reported abstract count to
425 source words against a true 240). `_paper_integrity.py` strips comments **only** for its
ref/label scan, never for the measurement-presence checks: one of the things those verify, the
aastex collaboration fix, is documented *in* a comment, so a comment-free view reports it as `LOST`.

### Companion documents: what was aligned, and the checker that did not exist

`README.md` was **already aligned** with the rescoped paper (new title; 16.7M, VJP, D1c, ApJS all
present). Its seven high-precision numbers that the paper does not print are all either explicitly
caveated legacy rows or supplementary cost detail; they are now listed with reasons in
`scripts/_check_md.py` so they cannot be mistaken for drift.

Two documents were not aligned, and one of them mattered a great deal:

* **`PAPER_v2.md` deleted 2026-09-15.** It was a 2026-09-12 snapshot, 77 commits behind, still
  carrying the pre-route-B title *"…with a Verified Truncation Bound, at 2.3M Particles"*, with zero
  occurrences of `VJP`, `adjoint`, `Hessian` or `tidal` — i.e. it did not contain the paper's central
  contribution at all — and 33 numbers the paper no longer uses. Both scripts that referenced it
  (`_rename_theorem.py`, `_strip_provable.py`) already guard with `except FileNotFoundError`, so
  nothing breaks. **`paper.tex` is the single source of truth for every measured number.**
* **`covering_letter.md` rewritten for ApJS.** It was dated 2026-09-10, addressed **"To: The ICML
  Programme Committee (AI4Science)"**, carried the old title, and quoted five measurements the paper
  no longer contains. Worse, it systematically *understated* the paper: it asserted that the 2.3M
  result was "a memory-and-feasibility result, not a measured accuracy result at that scale", that
  "we report **no** bound-versus-measurement ratio", and that the distance-to-cell criterion was
  "not implemented" — all three are now false in the paper's favour, and all three were removed. It
  also cited "Appendices F and G" for the defects and reproducibility appendices; those are **H** and
  **N**.

**The checker did not exist.** `_check_md.py`'s docstring had claimed a "key-number sync check"
while its body only counted markdown table columns — so nothing in the repository could have caught
either document. It now builds the paper's number set (via `_check_tex.load_with_inputs`, so comments
are stripped) and fails on any high-precision number a companion document quotes that the paper does
not contain, unless that exact (document, number) pair is in `ALLOWED` **with a reason that is
printed**. A bare invocation — no documents — is now an error rather than a silent pass, which is the
bug that made this defect invisible in the first place.

Calibrated against the known positive: run on the pre-rewrite covering letter recovered from git, it
reports **all ten** absent numbers. And it immediately caught one in the *new* letter — a maximum
amplification factor of `0.714` taken from `PROVENANCE.md`, which is a **pre-D8** value; the paper
says `0.78`. That is the failure mode it exists to catch, and it caught a fresh instance on its first
real use.

### Environment

* **Local Python.** The old `.venv` had lost its uv-managed CPython 3.11 base and could not start at
  all. It was rebuilt on the system **Python 3.14.4** with CPU **`torch 2.14.0+cpu`**, `numpy 2.5.3`
  (PyPI publishes `cp314` wheels; `uv` is no longer installed). Note the version moved: the broken
  venv's leftover `site-packages` still contained `torch 2.13.0`, which is easy to mistake for the
  installed version. The check scripts are stdlib-only and also run under the bare system `python`.
* **`tectonic 0.17.0`** was re-fetched to `%TEMP%\tectonic\tectonic.exe`. **Run it with the working
  directory set to the repository root** — otherwise it fails with `primary input not available`.
  `tectonic -X compile paper.tex --keep-logs` is what produces the log the section above depends on.
* Current sizes: `paper.tex` **34 pages**, `paper_icml.tex` **29 pages**, `tectonic` exit 0 for both.

### Still open

1. `docs/ERRATA_FORMULAS.md` **OPEN-1** — the $\theta$-power reference "classical 3.0" in
   `PROVENANCE.md` has neither derivation nor citation. It no longer appears in the paper, so this is
   a repository-level provenance gap rather than a manuscript one.
2. `docs/ERRATA_FORMULAS.md` **OPEN-2** — A3 bounds the remainder with the cell's geometric size
   $R_c$, but the expansion is about the **centre of mass**, so the length that enters is
   $a_c=\max_b|y_b|$. `app:secondorder` states the dilation explicitly; A3 does not. Use one notation.
3. ApJS publication-charge tier unverified, and a waiver may need requesting (`VENUE_DECISION.md`).
4. Two overfull boxes remain: `appendices.tex` (≈48 pt, the unbreakable
   `\texttt{outputs/multipole\_order\_sweep\_tidal\_fixed.json}`) and `paper.tex` (≈9 pt). Cosmetic,
   but 48 pt is visible in print; `\path{...}` lets a path break at its separators.
5. **`paper_icml.tex` is generated.** Edit `paper.tex` and `scripts/make_icml_version.py`, never the
   derived file, then run `scripts/check_version_consistency.py`.
6. **The covering letter's date must be refreshed at submission.** It now reads 2026-09-15, which is
   when it was rewritten, not when it will be sent. Its ApJS framing assumes `VENUE_DECISION.md`
   still holds.
7. **The release/export step is not reproducible from the repository.** `_check_export_links.py` and
   `_check_release_complete.py` both reference a builder, `_retag_and_rebuild.py`, that is **not in
   the tree** and not on disk under `D:\my_projects`. Its `EXPECTED_ABSENT` whitelist therefore has no
   source of truth, and *which files the public repository contains cannot be determined from the
   repository*. Either the builder must be committed or the exclusion list written down.
8. **`v1.2-paper` is annotated and points at the last commit that changes a number or the
   manuscript** (a documentation-only commit is deliberately allowed to sit ahead of it — this very
   entry does). RESOLVED 2026-09-15, and it took two passes, the second of which is the instructive
   one. First the tag was moved forward from its old
   position to include the `\Propref` fix and three later commits. Then the identity rewrite above
   changed every hash — and `git commit --amend` **does not move a tag**, so after the rewrite the
   tag pointed at an **orphan sibling of the amended commit** rather than at `main`'s tip. It looked
   entirely healthy: annotated, correct message, plausible target.
   **The check that catches it is `git merge-base --is-ancestor <tag> main`.** Do that after any
   rewrite, and after any amend that a tag was meant to cover.
   **Rule going forward: a commit that changes a number or the manuscript must be followed by
   re-creating this tag; a documentation-only commit need not move it.** The tag message deliberately
   avoids naming commit hashes, since a rewrite invalidates them and the tag name is the stable
   handle.
9. **The data-availability SWITCH is DECIDED: clause (a), the public repository.** Chosen
   2026-09-15. It is **not yet written into the text**, and that is deliberate: clause (a) asserts
   "the repository **is** public", while the repository is **currently private** — moving it into the
   text now would ship a false availability statement, which is precisely the defect the covering
   letter was corrected for on the same day (see the commit *"covering letter: it claimed the
   repository is public, and it is private"*).
   **Precondition, in this order:** (i) make the repository public; (ii) *then* move clause (a) out of
   the comment block and delete the other two. The identity purge above is done, so (i) is the only
   remaining blocker.
   The rejected options, recorded so they are not re-litigated: (b) anonymized supplementary would
   require an anonymized mirror, and is blocked by open item 7 — the release builder is not in the
   tree, so *which files the public set contains cannot be determined from the repository*; and (c)
   "available on request" would make the paper's own sentence *"every number is produced by a script
   in the accompanying repository"* a promise no referee will collect on.
   Nothing currently asserts availability in either `paper.tex` or the covering letter.

---

## 0. One-paragraph situation

The original paper (differentiable Barnes–Hut multipole operator + a truncation bound,
applied to cosmological density reconstruction) is **not novel as originally framed**: the
remainder bound is classical, and the concurrent differentiable-FMM literature occupies the
operator. The density-reconstruction experiments were **withdrawn** for an unrelated reason (a
target leak in the node features — fixed, see §3). The paper has been **rescoped** to
(a) a first-of-its-kind exact-force validation at 2.3M particles, and (b) an error statement for
the **second** derivative (Hessian / tidal tensor), which the literature flags qualitatively but
never bounds. The user has decided to (i) attempt the theory for (b) — call it **route B** — with
a half-day feasibility scout, falling back to an empirical-only paper if no path appears, and
(ii) look for a new direction in their other assets.

**Status of route B: the decisive experiment (§5) has been RUN, on the synthetic series and then
re-run on the real 2.3M CAMELS snapshots. The order shift survives the second derivative —
`ratio·θ` is as constant for the tidal tensor as for the force — but the constant is
**data-dependent** (§5 Result 5), so a bound with a universal number is not supported. The
experiment also uncovered a defect (§2 R5) that invalidated every *previously reported* tidal
number; those have now been re-measured (§1a) and the paper's tidal sentence needs updating.**

---

## 0.5 Addendum — end of the 2026-09-12 evening session (read this before §1)

**Review round.** The paper was put through an adversarial review; five defects were found that a
referee could check mechanically, plus a sixth (the stale conclusion sentence) found by a second
reader. All are fixed in the paper-only commits: the negative literature claim is now scoped (D7,
with the unread Cheng–Greengard–Rokhlin line named in the bibliography as "cited but not read");
the `5.5174%` stability claim carries its synthetic-cloud scope; "we have not implemented" the
distance-to-cell criterion was false and is now a measured fix (Appendix H); "p=1 enters only the
order study" was stale; "essentially free in cost terms" for the quadrupole is false (1.36×); and
the tag sentence pointed at `v1.0-paper`, which predates D6 and gives **invalid tidal numbers**.
**The title changed**: "with a Verified Truncation Bound" promised a bound the paper does not give.

**Compliance.** The paper now has the **Impact Statement** ICML requires (mandatory, does not count
toward pages, must sit with the acknowledgements before the references). The availability sentence
is now TRUE as written and the release choice is a commented SWITCH in `paper.tex` — pick one clause
before submitting. **Target is ICML 2027, not 2026** (2026 closed in January and met in July); the
`icml2026` style and the CFP details must be re-checked against the 2027 call.

**Page budget.** Main body is 8 pages (conclusion on page 8, first appendix on page 10), 17 total.
Compliant. **Do not compact the measurements to save space** — the §4.3 physical metrics and the
Appendix H fix are what prior work does not occupy.

**Tags.** `v1.1-paper` is current and is placed on a commit that contains both `paper.tex` **and the
scripts/artifacts that produced every number**. `v1.0-paper` is superseded for everything tidal.

**Secret purge — the force-push is DONE, re-verified 2026-09-15.** The GPU-box password was removed
from the working tree and the local history was rewritten (`git filter-branch`, backup ref dropped,
reflog expired, gc'd). The note that used to sit here said **`origin/main` was still at the
pre-rewrite commit `b8a4b93` and still contained the password**; that is **no longer true** —
`b8a4b93` is not an ancestor of `origin/main` (`git merge-base --is-ancestor b8a4b93 origin/main`
exits 1). Credentials live outside version control in `D:\my_projects\_box_credentials.txt`.

**Identity purge — a second, independent leak, DONE 2026-09-15.** `ANONYMITY.md`'s first checkpoint
(commit author) was failing: four commits carried a **real email address** as their author —
`Apple-TWININGS <yagamilight0620@qq.com>`, three on 2026-08-31 and one on 2026-09-10, all of them
file deletions done through GitHub's web UI (committer `GitHub <noreply@github.com>`). No real email
appeared in any *tracked file*, so this was history-only.

Purged with a **conditional** `git filter-branch --env-filter` (rewrite only the commits whose author
email matched; the unconditional recipe in `ANONYMITY.md` would have rewritten all 274 identities and
every hash for no reason), plus `--tag-name-filter cat`, then original refs deleted, reflog expired,
`gc --prune=now`. `main` and all three tags were force-pushed.

Verified afterwards, because "the rewrite ran" is not evidence: content unchanged (the rewritten
`main`'s tree hash is byte-identical to the pre-rewrite one); every commit object's raw header
scanned, **zero** occurrences of the address; all three tags annotated and ancestors of `main` (see
open item 8 for why that check matters); the tree still green — `81 passed, 1 skipped`, and
`_check_md` / `_check_tex` / `_paper_integrity` / `check_version_consistency` all exit 0.

Pre-rewrite history is kept **outside the repository** at
`D:\my_projects\_laniakea_git_backup_pre_purge_2026-09-15.bundle` (`git bundle verify`: complete
history). **That bundle still contains the address — never upload it.** Anyone holding an older clone
must re-clone, or `git fetch --all && git reset --hard origin/main`; `git pull` cannot fast-forward
across a rewrite.

**E7 (single-cell geometry) — RUN, result in.** `scripts/probe_cell_geometry_constant.py` +
`outputs/cell_geometry_constant.json`. Invariance checks pass (rotation 5e-14, tracelessness measured
against the predicted softening term at ratio 1.00/1.22). Headline: `K = (ε₀/ε₁)·(R/r)` is finite
(max 59.6 tidal) but **not constant** — its ρ-slope splits by symmetry class: exactly
reflection-symmetric cells (two masses, a line, two clusters) have a vanishing octupole, the
quadrupole then removes **two** orders, and K ∝ 1/ρ with slope −1.00. Mirrored-random cloud as a
falsification test: slope −0.25 → −0.85 ✓. Consequence: the one-order form
`ε₁ ≤ C·ρ·ε₀` **survives** with C = 5.52 (tidal) / 8.90 (force), holding in **900/900** samples; the
binding geometry is the near-degenerate spherical shell. This also explains the aggregate drift of
§4.3 as a mixture of symmetry classes. **Not yet done:** §6 of the spec (the bridge from single-cell
K to the real snapshot's admitted cells) and E3 (VJP/adjoint error), which is the biggest remaining
conceptual gap — a paper selling differentiability has never measured a gradient through the operator.

---

### 1a. Exact-N-body validation of the complete operator, by sampled query nodes (NEW, first of its kind)

**RE-RUN 2026-09-12 with the corrected tidal tensor (§2 R5). The `tidal` columns below replace
the invalid ones; the `force` columns reproduce the first run to the quoted precision** (see the
determinism note below — "bit-identical" is NOT a thing on this GPU path). Ladder:
`bash scripts/rerun_sampled_validation.sh` (10 runs, 65 s on the box). Artifacts:
`docs/provenance/sampled_validation/exact_sampled_fixed[_quad]_n*_q*.json` (beside the invalid ones,
which stay committed as the before-state); run logs in `docs/provenance/exact_sampled_fixed_*.log`.

Key idea (unchanged): the brute-force reference is only needed at the nodes you report an error
for, so its cost is `O(Q·N)` not `O(N²)` — which makes the comparison affordable at 2.3M.
`BarnesHutTree.build_interaction_list` accepts `query_nodes=` for exactly this.

Data: `camels_2M3.npz` (CAMELS L25n256, subsampled), θ=0.5, ε=1e-4,
`mass_std = 0.0` (**the particles are equal-mass — any mass-variation argument is inert here**).
Monopole far field (`p=0`), with the previously reported value in parentheses:

| N | Q | force `mean_rel_err` | tidal `mean_rel_err` | ratio | cos(force) | cos(tidal) |
|---|---|---|---|---|---|---|
| 10,000 | 512 | 0.027775 *(=)* | 0.124150 *(was 0.051373)* | 4.47 *(was 1.85)* | 0.9999999 | 1.0000000 |
| 100,000 | 2,048 | 0.025732 *(=)* | 0.127748 *(was 0.049680)* | 4.96 *(was 1.93)* | 0.9999731 | 1.0000000 |
| 1,000,000 | 2,048 | 0.025610 *(=)* | 0.139563 *(was 0.049167)* | 5.45 *(was 1.92)* | 0.9999130 | 0.9999992 |
| 2,300,000 | 1,024 | 0.024929 *(=)* | 0.136239 *(was 0.049605)* | 5.47 *(was 1.99)* | 0.9999463 | 0.9999997 |
| 2,300,000 | 2,048 | 0.024071 *(=)* | 0.140502 *(was 0.050200)* | 5.84 *(was 2.09)* | 0.9996430 | 0.9999603 |

Complete operator `p=1` (monopole + quadrupole — new in this run, the strongest version):

| N | Q | force | tidal | ratio | cos(force) | cos(tidal) |
|---|---|---|---|---|---|---|
| 10,000 | 512 | 0.017023 | 0.088616 | 5.21 | 1.0000000 | 1.0000000 |
| 100,000 | 2,048 | 0.016752 | 0.092640 | 5.53 | 0.9999895 | 1.0000001 |
| 1,000,000 | 2,048 | 0.016854 | 0.100769 | 5.98 | 0.9999644 | 0.9999992 |
| 2,300,000 | 1,024 | 0.016369 | 0.100418 | 6.13 | 0.9999814 | 0.9999999 |
| 2,300,000 | 2,048 | 0.016028 | 0.100757 | 6.29 | 0.9994239 | 0.9999432 |

(`cos` marginally above 1.0 in two cells is float32 rounding inside `cosine_similarity`.)

Robust statements:
* **Accuracy is essentially independent of N** at fixed θ, across 230× in scale — now true of the
  tidal tensor too (p=0: 0.124–0.141; p=1: 0.0886–0.1008, no trend in N).
* **Query-sampling error bars** (5 query draws at 2.3M/Q=2048, particle set and tree held fixed;
  `outputs/e4_seed*_n2300000_q2048.json`): force 0.02434 ± 0.00029 (1.2%) and tidal
  0.1381 ± 0.0024 (1.7%) at p=0; force 0.01601 ± 0.00027 and tidal 0.1004 ± 0.0012 at p=1. Every
  cross-configuration difference in the table is several times this.
* ⚠ **The pipeline is NOT bit-deterministic on GPU.** Three identical 2.3M runs give p=0 statistics
  agreeing to ~1e-7 (float32 round-off) but p=1 statistics varying at ~0.4% — larger only because
  the p=1 error is ~3× smaller, so the same field-level noise is a bigger fraction of it. Both are
  below the query-sampling spread above. Never write "bit-identical" about a GPU run of this
  pipeline; `scripts/check_gpu_determinism.sh` regenerates the evidence.
* **At θ=0.5 the second-derivative error is ≈5–6× the force error**, not the ≈2× the invalid
  tensor suggested: 4.47–5.84× (monopole far), 5.21–6.29× (complete operator). **This is the
  number the paper should quote.**
* The quadrupole buys ~1.4–1.5× on the force and ~1.4× on the tidal at θ=0.5 on this data.
* Caveat: `global_rel_err` is noisier and grows with N (dominated by the largest-|a| nodes);
  prefer `mean_rel_err` / `median_rel_err` for cross-N statements. For the tidal tensor this
  matters *more*, because the norm-weighted statistics are outlier-dominated (§5 Result 4).


### 1b. Pre-existing, still valid

| Result | Artifact |
|---|---|
| `ratio·θ = 1.171843 ± 0.064655` (scatter 5.5174%) over 21 settings, **force**, p=0 vs p=1 — ⚠ **synthetic cloud only; on real CAMELS data the same quantity drifts by 2.2× across θ (§5 Result 5)** | `outputs/multipole_order_sweep.json` |
| Complete operator vs exact N-body at N=2000: global rel err 0.019235, cos 0.999815 | `outputs/exact_nbody.json` (⚠ keys misnamed `far_field_*`; the value **is** the complete operator) |
| Forward-pass time grows 20.245353× over N=1000→20000 | `outputs/scaling.json` |
| Peak memory at 2.3M: 11794.97 MB uncapped, 3780.78 MB capped at 2.5M entries | `outputs/memory_hmmp_2M3_{uncapped,capped}.json` |
| θ=0.70 breakdown (centre-of-mass criterion admits overlapping cells) | `outputs/multipole_order_sweep.json` rows with θ=0.70 |

### 1c. The θ sweep of the complete operator (measured, but see §2 for what it does NOT show)

> ⚠ **The `tidal` column is INVALID — see §2 R5** (wrong tensor, and monopole far field only).
> The `force` column is unaffected. A corrected sweep at the same grid is now in
> `outputs/multipole_order_sweep_tidal.json`; the corrected tidal error is ~2.5–3.5× the force
> error at θ=0.5 (not the "≈2×" quoted below), and its θ-power is 3.56, not an anomaly.

N=100,000, Q=2,048, 3 seeds. `global_rel_err` (mean over seeds):

| θ | force | tidal | ratio |
|---|---|---|---|
| 0.20 | 2.37e-04 | 2.65e-03 | 11.20 |
| 0.30 | 7.27e-04 | 6.70e-03 | 9.22 |
| 0.40 | 1.82e-03 | 1.21e-02 | 6.67 |
| 0.50 | 4.53e-03 | 1.39e-02 | 3.06 |
| 0.60 | 1.26e-02 | 1.45e-02 | 1.15 |

Median-based ratios: 8.31 / 6.57 / 4.96 / 2.56 / 1.27. Same trend.
Artifacts: `/root/autodl-tmp/outputs/thetasweep_th*_seed*.json`.

The **force** column matches the classical `θ²/(1-θ)²` prediction well (measured exponent 3.22
vs predicted 3.03 over θ≤0.5) — which is a useful sanity check that the measurement pipeline is
sound.

---

## 2. RETRACTED / UNCONFIRMED — do not build on these

**(R1) "The second-derivative error has an anomalous θ-scaling (θ^1.8 vs θ^3.6 for the force),
so the classical one-order-per-derivative extrapolation fails."**
**UNCONFIRMED. Do not claim this.** The comparison conflates three things: the genuine far-field
truncation error, how much of the field the far cells carry, and — critically — the **denominator**,
since `‖T_total‖` is itself θ-dependent (as θ grows, a different set of particles is summed
exactly in the near field). Dehnen's bound is an **absolute** per-interaction remainder; our
sweep is a **relative error against the total field**. The two are not comparable as they stand.

**(R2) The far-field diagnostic written to settle (R1) is itself buggy.**
`scripts/diagnose_farfield_scaling.py` expands admitted far cells with
`tree.expand_leaf_particles(...)`. That function is **only correct for leaf cells**, but
`far_cell` contains cells at **all** levels, including internal nodes — so the expansion silently
drops entire subtrees, and the "exact reference" is not a sum over the same source set.
Symptom to recognise: the absolute far-field error barely moves with θ (42.04 → 46.22 for
θ=0.2→0.5), which is impossible for a multipole truncation error. **Do not cite its output.**
Either fix it (expand all *descendant* particles of a cell, not just leaf children) or abandon it
in favour of §5.

**(R3) The density-reconstruction section (MSE tables, baseline comparison, P(k), physics-injection
ablation, 200-epoch paired tests).**
Withdrawn. Cause: `construct_cosmic_graph` built node features as
`[log1p(true_density), velocity.std(dim=0).expand_as(...).norm(dim=1)]`, so that
`x[:,0]` was **bit-identical** to the regression target (max abs diff 0, Pearson r = 1.0,
MSE 0 for a copy) and `x[:,1]` was a **global constant** (349.1930 everywhere). Every method sat
at the predict-the-mean floor (held-out MSE 0.031807). A control with non-leaky features
(`[|v|, v_z]`, 100K, 30 epochs) found HMMP does **not** win: GT 0.025726 vs HMMP 0.027378.
Fixed in `src/laniakea_hmmp/data/graph.py`; pinned by `tests/test_graph_features.py` (6 tests).
Details: `docs/PROVENANCE.md` §3.0, and Appendix F of `paper.tex`.

**(R4) "The bound is novel for a differentiable message-passing operator."**
Retracted. See §4. The paper now says so explicitly.

**(R5) Every tidal tensor this project computed before 2026-09-12 is invalid.**
Found while doing §5. Two independent defects in the same three lines, which were copy-pasted
across `scripts/exact_nbody_sampled.py`, `scripts/probe_tidal_scaling.py` and
`scripts/diagnose_farfield_scaling.py`:

| # | Defect | Evidence |
|---|---|---|
| 1 | The tensor was built as `3 d d^T / r^2 − I / r^3`, but the Jacobian of `a = m d / r^3` is `3 d d^T / r^5 − I / r^3`. The first term was missing `1/r^3`, so the object is dimensionally inconsistent and correct only at `r = 1`. | Against `torch.autograd`: at R=0.2 the legacy `T_xx` is −122.0 where the Jacobian is +250.0; at R=5 it is 2.992 vs 0.016; at R=1 they coincide exactly — which is why it hid. `scripts/diagnose_tidal_convention.py`, `outputs/tidal_convention_diagnostic.json` |
| 2 | No quadrupole contribution to the tidal tensor existed anywhere, so the far field of every "tidal" number was **monopole-only** even when the force used the quadrupole. | `far_field_acceleration` had the quadrupole force branch; every tidal sum in the repo added only the monopole term. Fixed in `hmmp.py` + `exact_field.py`. |

Magnitude of the damage, on the n=2000 synthetic cloud: `‖legacy − correct‖ / ‖correct‖ =
1280.5`, and the legacy object was **86.1% isotropic** (a scalar times the identity) where the
true tidal field is traceless (isotropic fraction `0.0000`). It was dominated by `Σ_j m_j/r³`,
i.e. by the nearest neighbours, not by the tidal field at all.

Consequences, all of them now recorded rather than silently fixed:

* §1a's `tidal` columns, §1c's `tidal` column, the "tidal error ≈ 2× the force error at θ=0.5"
  statement, and the `paper.tex` sentence about measuring the tidal error at 2.3M are all
  **stale**. The corrected value is ~2.5–3.5×, not 2×.
* The old R1 "anomalous θ^1.8 tidal scaling" was partly this defect; with the correct tensor the
  tidal θ-power is 3.56 against the force's 3.23 (§5).
* The **force** columns everywhere are unaffected (verified: the new sweep reproduces the
  published force `ratio·θ` exactly on the CPU sweep, and the sampled ladder's force column
  reproduces at the quoted precision — see the determinism note in §1a).

**Resolution.** One canonical, autograd-pinned reference now exists
(`src/laniakea_hmmp/models/exact_field.py`), the operator carries both derivatives
(`HMMPLayer.far_field_acceleration_and_tidal`, `near_leaf_acceleration_and_tidal`), all three
legacy scripts were corrected and marked, and `tests/test_tidal_tensor.py` fails if either
defect returns — including a case that documents the old expression's wrongness.

---

## 3. What the paper currently claims

> 📄 **PAGE BUDGET — do not "helpfully" compact this paper.** The venue limit applies to the main
> body and **excludes references and appendices**. Current layout: main body pages 1–7/8, references
> 8–9, appendices 10–15 (15 pages total). **We are compliant, with room to spare** — the earlier
> "main body ≲5 pages" line in this file was stale and is the reason this note exists. In particular
> **do not trim §4.2's measurement table or the limitations paragraphs to save space**: the measured
> second-derivative error, the order shift, and the explicit constraint any future bound must satisfy
> are exactly the material prior work does *not* occupy, so compressing them deletes the paper's
> contribution while saving nothing that needs saving. If a later edit does push the main body past
> 8 pages, compact *then* — and compact something other than the measurements.

> ✅ **The `paper.tex` numbers edit is DONE** (HEAD, paper-only commits). The abstract, the intro and
> the contribution list no longer promise a second-derivative remainder that the paper does not
> contain; §4.2 has its own subsection with the 2.3M force-and-Jacobian table and the data-dependence
> qualification; §5 states plainly that the remainder is the one structural claim not delivered; and
> defect (D6) is disclosed in the appendix. `tectonic` exits 0, no undefined refs.

`paper.tex` (compiles clean with tectonic, exit 0, **15 pages** — main body 1–7/8, references 8–9,
appendices 10–15; 72/72 CPU tests pass). Title: *"Differentiable Barnes--Hut: A Hierarchical
Multipole Operator with a Verified Truncation Bound, at 2.3M Particles"*. Contribution structure as
of now:

1. **Honest provenance of the bound.** §3.3 now cites Dehnen 2002 eqs (26)(27) and (12) directly
   and states that differentiability does not enter the remainder. Do **not** re-introduce a
   novelty claim here.
2. **The second-derivative error, measured** (route B) — delivered as measurement, explicitly *not*
   as a bound: the tidal tensor is $5$–$6\times$ the force error at $\theta=0.5$, its order shift
   survives differentiation (`ratio·θ` = 0.86 vs the force's 1.19 on controlled clouds), and §5 says
   in as many words that the remainder is left open. Do **not** upgrade this to "we give a bound".
3. **Validation at 2.3M** (§1a above) — delivered for the force *and* its Jacobian, both re-measured
   after R5. Accuracy flat in N from $10^4$ to $2.3$M.
4. **Opening-criterion failure characterisation** — delivered, and §5 Result 4 adds the measured
   contribution: at θ=0.15, 20 of 32,000 nodes carry 95% of the absolute tidal error, and the
   `surface` criterion already in the tree removes most of that tail at θ=0.5.

`Related Work` already positions against JZ-FMM, jaxFMM, Neural FMM and MGNO. Nine bibitems were
added this session (Dehnen 2002/2014, Salmon & Warren, Grama, JZ-FMM, jaxFMM, Neural FMM, MGNO).

---

## 4. Literature verdict (three independent sweeps; full detail in the workspace report)

**Occupied — cite, never claim:**
* Forward force remainder with order-dependent constants — **Dehnen 2002**, JCP 179, 27
  (arXiv:astro-ph/0202512): eq (26) potential `θ^(p+1)/(1-θ)·M/R`; eq (27) force
  `(p+1)θ^p/(1-θ)²·M/R²`; eq (12) `∝θ^(p+2)/(1-θ)²·r_max^(d-2)`. Also
  *"The dipole M¹_B vanishes by construction"* (§2.1) and *"with constant θ … the relative error
  introduced by every single interaction is approximately constant"* (§2.3).
* Rigorous worst-case treecode MAC analysis — **Salmon & Warren 1994**, JCP 111, 136: conventional
  BH MAC can give **unbounded** errors unless **θ < 1/√3 ≈ 0.577**. (Our θ=0.70 breakdown sits
  exactly across this classical threshold — it is a rediscovery, not a discovery.)
* Per-interaction error estimate driving adaptive order — **Grama, Sarin & Sameh 2000**,
  SIAM J. Sci. Comput. 21(5), 1790.
* Differentiable hierarchical multipole operator — **JZ-FMM**, Stücker & Foldal,
  arXiv:2609.09307 (2026-09-08): GPU-native differentiable FMM, 10⁷ particles in ~100 ms,
  custom VJP. **The word "bound" appears 0 times**; gradient accuracy is convergence plots only.
* **jaxFMM**, Kraft et al., JCP 564, 115130 (2026), arXiv:2511.15269: bounds the **potential** only,
  quoting Engblom et al. 2010.
* Learned hierarchical multipole operator — **Neural FMM**, Fognini, Betcke & Cox,
  arXiv:2509.20591 (2025-09): MLP translation operators, **zero theorems**.
* **MGNO**, Li et al., NeurIPS 2020, arXiv:2006.09535: borrows the FMM block structure only; the
  arXiv source contains a **commented-out** sentence from the authors — *"our derivation … is not
  rigorous"*.

**Partially occupied — position against:**
* **Dehnen 2014**, arXiv:1405.2255, §7.4 "The tidal field": *"FMM can also be used to approximate
  the Hessian T_b = ∇∇Ψ(x_b) … Note, however, that the accuracy of this approximation is lower
  than that for the acceleration."* **That sentence is the entire treatment** — no bound. Dehnen
  2002 contains "Hessian"/"tidal"/"second derivative" **zero** times.
* **JZ-FMM** §4.1/§4.6: gradient ≲10⁻² vs force ≲10⁻³ at p=5, with the practical recommendation to
  use a more conservative opening angle. Empirical only.

**Genuinely open (best current evidence):**
> An error bound for the **gradient/adjoint (second derivative, tidal/Hessian) of a hierarchical
> multipole gravity evaluation** — an inequality in expansion order p, opening angle θ and the
> forward force error, *derived* rather than plotted. Not present in the differentiable-N-body
> literature, the classical forces-and-derivatives tree/FMM literature, or the AD/adjoint
> error-analysis literature.

**Narrowing (checked; do not overclaim):** **Neural-HSS** (arXiv:2602.18248) has a real ε-rank
truncation theorem, but for an **HSS-format grid PDE solver** — bounds the *target kernel*, not a
trained network's output, and has no multipole expansion, no translation operators, no octree
near/far, no particles. **MSNN** (arXiv:2410.18439) has a rigorous **H¹ solution-error** bound for
a multiscale learned Green's-function network — but **a priori existence**, indexed by ε and
widths, not by tree depth or order. Neither touches a multipole gravity operator or the second
derivative.

**Methodological warning discovered the hard way:** a grep for `\begin{theorem}` produces **false
negatives**. MSNN uses `\begin{thm}` and was first reported as having "zero theorems". Search
abbreviated names too (`thm|prop|lem|cor|assump|defi`). Conversely, **absence of theorem
environments does not mean absence of a bound** — Dehnen 2002 has none and still proves eqs
(26)(27) as plain equations in an appendix. Verified locally: none of the saved full texts
(`lit/dehnen2002.txt`, `dehnen2014.txt`, `jaxfmm.txt`, `jzfmm.txt`, `li2023.txt`) contain any
theorem-like environment under either naming convention.

**Still unverified — highest priority:**
1. **CloudNFMM**, OpenReview `AZUkoHjSEx` (Betcke's UCL group, same as Neural FMM), *"A Hybrid
   Hierarchical and Local Neural Operator Inspired by the Fast Multipole Method"*. OpenReview is
   CAPTCHA-locked (403 on pdf/forum/api, proxy also blocked) from both the agent and the
   subagents. **Needs a human with a browser.** Search the PDF for `Theorem` and `bound`. This is
   the single thing that could unseat the "open" verdict.
2. The classical 3-D FMM error theorems — **Greengard & Rokhlin 1987**, **Cheng, Greengard &
   Rokhlin 1999**, **Barnes & Hut 1989**, **Salmon & Warren 1994** — were never read (paywalls /
   ADS 405). One report calls this "the one plausible place a pre-existing derivative bound could
   hide". **Not closed.**
3. "Optimizing Translation Operator Calculation in MLFMA Based on Neural Network Integration",
   IEEE doc 10966730 (2025) — a *learned* MLFMA translation operator; paywalled.

---

## 5. THE BLOCKING EXPERIMENT — DONE (2026-09-12)

**The multipole-order sweep extended to the tidal tensor.** Script:
`scripts/sweep_multipole_order_tidal.py` → `outputs/multipole_order_sweep_tidal.json`
(210 s, CPU). Same tree, same interaction list, same query nodes for both orders; only the
derivative count changes.

### What had to be built first

The quadrupole contribution to the tidal tensor did not exist anywhere in the repository
(`far_field_acceleration` had the quadrupole force; the tidal was monopole-only everywhere).
It is now in `HMMPLayer.far_field_acceleration_and_tidal` / `near_leaf_acceleration_and_tidal`,
verified against `torch.autograd` rather than against a hand-copied formula
(`tests/test_tidal_tensor.py`, 11 tests). The differential of `a_quad` is

```
T_quad = (1/2) [ 6 D + (3 trD - 15 Q) I - 30 ( (D rhat) rhat^T + rhat (D rhat)^T )
                 - (15 trD - 105 Q) rhat rhat^T ] / r^5 ,     Q = rhat^T D rhat
```

(the `-30` cross term and the `+105 Q`, both of which the naive differentiation drops, are what
make it symmetric and reproduce the analytic two-mass cell increment `+24 m h²/R⁵`).

### Result 1 — the pipeline is validated by the FORCE column

The new script reproduces `outputs/multipole_order_sweep.json` **exactly** on the force
column (e.g. n=2000, θ=0.20: `ratio·θ = 1.2007` in both; n=32000, θ=0.5: `1.1981` both) — this one
is CPU and the two code paths are asserted tensor-identical by
`tests/test_tidal_tensor.py::test_combined_far_field_force_is_identical_to_the_force_only_path`, so
here "exactly" is the verified kind. Over
θ ≤ 0.5 and all three N: **`ratio·θ = 1.192 ± 2.4%` relative scatter**. So whatever follows for
the tidal is measured by a pipeline that is known-good on the quantity we already trust.

### Result 2 — `ratio·θ` IS constant for the tidal tensor

Per-node relative error, `mean_rel_err(p=0) / mean_rel_err(p=1)`, times θ:

| θ | 0.15 | 0.20 | 0.25 | 0.30 | 0.40 | 0.50 | 0.60 | 0.70 |
|---|---|---|---|---|---|---|---|---|
| force | 1.230 | 1.172 | 1.159 | 1.182 | 1.223 | 1.185 | 1.051 | breakdown |
| **tidal** | 0.914 | 0.882 | 0.868 | 0.844 | 0.839 | 0.811 | 0.772 | breakdown |

(per-θ values averaged over N = 2000 / 8000 / 32000)

* **mean `ratio·θ` = 0.860 with 4.2% relative scatter** over the valid θ ≤ 0.5 cells — i.e. the
  tidal constant is *as constant as the force's* (2.4%). A different constant is fine (§5 said
  so): what matters is that the omitted multipole term is again exactly one order above the
  retained one.
* The drift is systematic and mild: −11% from θ=0.15 to θ=0.5 at fixed N, and −3.5% per factor
  4 in N. The force column drifts the same way (−9% over the same θ range), so this is a
  property of the measurement, not of the second derivative.
* **Route B is empirically viable.** Differentiating the classical force remainder, with the
  p=0 case treated separately (§6), is now a defensible plan rather than a hope. The empirical
  constant to reproduce is ≈0.86 (force 1.19), not 1/2 or 1.

### Result 3 — the retracted R1 anomaly does NOT come back

With the corrected tensor the θ-power of the p=0 error over θ ≤ 0.5 is **force 3.23, tidal
3.56** (classical prediction 3.0). The old "tidal scales as θ^1.8" claim (R1) was retracted for
a denominator reason; with a correct tensor it simply does not appear. Two separate defects
were feeding it (R1's denominator, R5's tensor). **Do not resurrect the anomaly claim.**

Measured cost of the second derivative at the operating point θ=0.5, corrected:
`mean_rel_err` tidal/force = **3.52** (n=32000), 3.20 (n=8000), 2.97 (n=2000) — the second
derivative is ~3× worse, not ~2×. (The old "≈2×" came from the invalid tensor.)

### Result 4 — the ABSOLUTE error ratio is a trap; do not use it

The script also reports the denominator-free version, `‖operator − exact‖` over the whole query
set (the near field is exact and cancels, so this is a pure far-field remainder norm — the
clean version of R1's concern). It does **not** behave: at θ=0.15 the N=2000/8000/32000 values
are 7.08 / 3.14 / 1.41, against ~6.7 expected from 1/θ.

Cause, established with `scripts/diagnose_tidal_error_norm.py`
(`outputs/tidal_error_norm_diagnostic.json`), not guessed:

* At n=32000, θ=0.15, **20 nodes out of 32,000 carry 95.4% of the absolute tidal error**, and at
  those nodes `err(p=0)/err(p=1) = 1.008` — the two orders fail *identically* there, so they
  drag the norm ratio towards 1. The bulk behaves exactly as theory says (per-decile ratios
  5.1–6.6 at θ=0.15; 1.45–1.81 at θ=0.5).
* It is **not** float32 round-off: the cancellation floor `eps32 · Σ|terms|` sits 6–7 orders of
  magnitude below the errors (median floor ~4e-6 vs median error ~3e-3 at n=32000).
* The outliers are nodes whose nearest admitted far cell is nearly overlapping, i.e. the
  classical centre-of-mass-criterion failure (Salmon & Warren θ < 1/√3, §4) showing up at small
  θ as a tail rather than as a breakdown. Switching to the `surface` opening criterion already
  in the tree cuts the top-20 share at θ=0.5 from **61% → 35%** and raises the global abs ratio
  from 1.38 to 2.17 (`outputs/tidal_error_norm_diagnostic_surface.json`); at θ=0.15 the tail
  survives (96%).

**Rule for the paper: report the per-node relative-error ratio for order comparisons; the
absolute norm is outlier-dominated and is the same class of mistake as R1.**

### Result 5 — the constant is NOT universal: it depends on the data (added after the box re-run)

`scripts/sweep_multipole_order_tidal_camels.py` runs the same order sweep on the real CAMELS
snapshots (N=100000, Q=2048, same operator implementation as §1a), and the answer is different
from the synthetic cloud — in a way that matters for a *bound*:

| data / config | force `ratio·θ` (θ=0.15 → 0.6) | mean ± scatter | tidal `ratio·θ` |
|---|---|---|---|
| synthetic, all nodes (the §5 table above) | 1.230 → 1.051 | **1.192 ± 2.4%** | **0.860 ± 4.2%** |
| synthetic, sampled pipeline, max_leaf=8 | 1.227 → 1.083 | 1.219 ± 6.4% | 0.819 ± 5.4% |
| synthetic, sampled, equal masses | 1.336 → 0.915 | 1.153 ± 12.5% | 0.787 ± 7.6% |
| **CAMELS, sampled, max_leaf=8** | **1.686 → 0.776** | **1.208 ± 31.7%** | 0.797 ± 8.3% |
| CAMELS, sampled, max_leaf=16 | 1.693 → 0.769 | 1.207 ± 32.5% | 0.755 ± 6.4% |

* Same pipeline, same tree config, only the **data** differs → the synthetic column is flat and
  the CAMELS column declines monotonically by **2.2×** over θ ∈ [0.15, 0.6]. Equal masses and
  `max_leaf` are excluded as explanations (the two middle rows).
* On the real data the **force** constant drifts *more* than the tidal one (2.2× vs 1.27×). So
  "the second derivative's order shift is messier than the force's" is **not** a general
  statement — on the synthetic series it is the reverse. Do not write either as if universal.
* `size_pad` (the root cell size, i.e. what "θ" is measured against) moves the whole curve by
  ~10%: `pad=1.0` gives force 1.037 ± 24.7% against `pad=1.05` giving 1.208 ± 31.7% on the same
  data. Any quoted constant must name the padding.
* **Consequence for route B:** the order shift is real and robust (the ratio is >1 everywhere and
  tracks 1/θ in all five configurations), but a bound with a universal numerical constant is
  **not** supported by these measurements. The bound has to be stated with the data-dependent
  factor left explicit, or the empirical half has to be quoted per dataset.

### What still has to happen

1. **`paper.tex` update.** §1a is re-run and correct now (force unchanged, tidal ≈5–6× not ≈2×,
   `p=1` numbers available for the first time); the paper still carries the old tidal sentence and
   numbers, and §4.2's `1.1718 ± 0.0647` needs qualifying as synthetic-only. Nothing else blocks.
2. Then §6: derive the p=0 remainder separately, since the naive `(p+1)(p+2)θ^(p-1)/(1-θ)³` form
   diverges as θ→0. Empirical targets: `ratio·θ ≈ 0.86` (synthetic, tidal), and on real data the
   same quantity but with a factor-2 drift over θ that the theory has to allow for.



---

## 6. Route B — the theory, and its risk

Goal: a remainder bound for the second derivative of a truncated multipole expansion,
`‖R_p(∇∇Φ)‖ ≤ …`, with the order shift relative to the force remainder made explicit.

Why it is not merely bookkeeping: the naive "one order of θ per derivative" extrapolation gives
`(p+1)(p+2)θ^(p-1)/(1-θ)³·M/R³`, which is **manifestly wrong at p=0** (it would diverge as θ→0),
so the pattern cannot simply be differentiated from Dehnen eq (27). The p=0 case needs its own
treatment. That is the actual work.

Risk: this may bottom out into "a routine extension nobody bothered to write down", which a
reviewer can dismiss. Mitigation is the empirical half (§1a), which stands on its own.

Time box: the user agreed to a **half-day feasibility scout**. If no path appears, fall back to an
empirical-only paper (F1 below).

---

## 7. Fallback paper (F1), if route B fails

Empirical only, honest positioning, all numbers already in hand:
1. Exact-force **and tidal** validation of a hierarchical multipole operator at 2.3M particles by
   sampled queries — first of its kind; accuracy N-independent from 10⁴ to 2.3M; the second
   derivative's relative error is ≈2× the force's at θ=0.5.
2. The force remainder reproduces the classical `θ²/(1-θ)²` scaling (a validation of the pipeline).
3. Where the centre-of-mass criterion fails (θ=0.70), with the classical θ<1/√3 threshold cited as
   prior art.
4. Full provenance and a disclosed-defect appendix.

Realistic venue: workshop or domain journal, **not** ICML main track. The user knows this and has
chosen to submit to ICML anyway, with a fallback venue if rejected. **Condition the agent must
hold: the paper must not contain a novelty claim that a reviewer can falsify by opening Dehnen
2002 or JZ-FMM.**

---

## 8. Asset survey (the user's other projects) — where a *new* direction may live

Surveyed `D:\代码资产` and `D:\my_projects`. The two directly relevant items:

| Asset | Why it matters |
|---|---|
| **`D:\my_projects\分子动力学 (MD) + 图神经网络 (GNN) + 强化学习 (RL)\hybrid-md-gnn-rl`** | Contains a **second, independent Barnes–Hut** (`md/barnes_hut.py`, Numba/flat-array) plus `analysis/scale_bh.py` (exact vs BH scaling benchmark). Domain: DNA-templated SiO₂ nanoparticle self-assembly, with a CHARMM36+CLAYFF+TIP3P all-atom forcefield — i.e. **long-range electrostatics**. Also has GNN state encoding and a QUBO/Ising+PPO RL layer. |
| **`D:\my_projects\Ising-Decoding\octree_qubo_keyframe`** | A separate octree method (geometry-aware QUBO coupling for video keyframe selection). `FINDINGS.md` documents a **conclusion reversal** after finding a λ scale bug — same honesty culture as `PROVENANCE.md`. |

**Recommended new direction: long-range electrostatics in learned potentials (MLIPs).**
Rationale: the literature sweep found ~15 works from 2023–2026 on learned long-range
electrostatics (Ewald/PME, latent and polarizable multipoles — Group D of the report) and **all of
them are empirical with no error bounds**. MD is precisely where force **derivatives** matter
(vibrational spectra, stability, elastic constants). The user owns an MD project to ground it, a
second Barnes–Hut implementation, and the one measured result that is genuinely new (§1a). In
cosmology we compete with JZ-FMM; in MLIP electrostatics the hierarchical-multipole corner is
thinner.

Other surveyed assets, not yet assessed in depth: `GEV-SASA` (attention geometry / critical
phenomena / hardware-aware sparse attention, has PROVENANCE.md), `camel` (CAMELS, 2552 files),
`DSA+HMMP`, `CGA`, `EMPR`, `HCG-Hierarchical-Context-Gating`, `TAG`, `lmss-reference-state`,
`Professional Agent`, `具身智能`, `QUANT`, `carbon-aware-serving`; and in `D:\代码资产`:
`实验_扫描_基准`, `注意力_稀疏_算力优化`, `脑科学_连接组`, `生成模型_扩散视频`.

---

## 9. Environment and access

* **GPU box** (the user must power it on; it was switched off after this session):
  `ssh -p 47335 root@connect.nma1.seetacloud.com`, 4× A800 80 GB, torch 2.8.0+cu128.
  **Credentials are deliberately NOT in this repository** — they live in the local file
  `D:\my_projects\_box_credentials.txt`, which sits outside version control. Read that file for the
  password and the askpass setup. Do not copy credentials back into any tracked file.
* **The box is not a git checkout.** Sync individual files with `scp -P 47335`. Never delete
  anything under `/root/autodl-tmp` outside `Laniakea-HMMP` and `_cand`.
* **`PYTHONPATH=/root/autodl-tmp/Laniakea-HMMP/src` is mandatory** — `laniakea_hmmp` is not
  installed into the box's conda env, and omitting it produces
  `ModuleNotFoundError: No module named 'laniakea_hmmp'`.
* Python on the box: `/root/miniconda3/bin/python` (there is no `python3`).
* Data: `/root/autodl-tmp/camels_2M3.npz`. Outputs: `/root/autodl-tmp/outputs/`.
* **Local** machine: CPU-only torch 2.13.0; venv at `.venv`; no LaTeX, but **tectonic 0.17.0**
  is downloaded at `%TEMP%\tectonic\tectonic.exe` — compile with
  `& "$env:TEMP\tectonic\tectonic.exe" --keep-logs paper.tex` from the repo root (exit 0 = clean).
* Static pre-flight checks (no TeX needed): `scripts/_check_tex.py`, `scripts/_check_latex.py`.
  Both have known false positives: `_check_tex.py` cannot parse natbib's
  `\bibitem[Author(Year)]{key}`, and `_check_latex.py` flags math spanning a source line break.
* `git` remote is private (`Apple-TWININGS/Laniakea-HMMP`); commits authored
  `Anon <anon@submission.neuro>`. Push over the network can exceed the 420 s command cap on the
  tag push — run it as a background job.

---

## 10. Process lessons (worth keeping)

1. **Check novelty before investing.** In this project the literature check came *after* four
   rounds of paper revision and a large experiment campaign. The order was backwards and it cost
   real time. Rule: any topic expected to take more than a day gets a novelty check first.
2. **A paper can be internally flawless and still not novel.** An external reviewer reading only
   the PDF (as the user's web-model reviewer did, and it was right about everything it could see)
   cannot detect either a data leak or a four-day-old competing preprint. These are different
   questions and need different checks.
3. **Never trust a probe you have not debugged.** Three probes in this project returned confident
   nonsense: an exact-force computation with a flipped sign (constant 2.0 relative error); a tidal
   tensor without self-interaction masking (inflated to `1e14` by `1/ε³`); and — the worst — a tidal
   tensor missing one factor of `1/r³` (§2 R5), which invalidated **every** tidal number this
   project ever produced. The first two were caught by sanity-checking magnitudes. The third
   survived four rounds of revision and was finally caught by a **physics invariant**: the Hessian
   of `1/r` is traceless, because its trace is `∇²Φ`, and `∇²(1/r) = 0` away from sources. The wrong
   formula gave an 86.1% isotropic component; the right one gives `0.0000`.
   **Prefer an invariant to a magnitude check** — it is exact, costs nothing, and a
   plausible-looking number cannot fool it.
4. **Instrument for the alternative explanation — and then actually exclude it.** Before
   interpreting a scaling result, ask what else could produce it. Here the θ-dependent denominator
   was the obvious rival explanation for R1; it was *raised but not excluded*, and the "anomaly"
   turned out to be an artefact of the R5 tensor defect instead. Note also that an instrumented
   check is only worth what its own validation is worth: the diagnostic written to settle R1 was
   itself buggy (R2). **Calibrate a new pipeline against a result you already trust before believing
   its new output** — the tidal sweep did exactly this by reproducing the published force column
   digit-for-digit (`1.2007` at n=2000/θ=0.2), which is the only reason its new numbers are
   believable. That calibration step was skipped the first time round and cost a full retraction.
5. **Disclosing a defect costs less than being caught.** `docs/PROVENANCE.md` and the paper's
   Appendix F now record the target leak, the quadrupole bug, the tidal-tensor convention error
   (R5), two misnamed artifact keys, a table transcribed from a different run, and an inert seed
   control. **That record is the strongest part of this repository** — and R5 in particular is why
   a reader should trust the corrected numbers more than they would have trusted the old ones.
