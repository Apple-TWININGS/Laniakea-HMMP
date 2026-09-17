# What each check is, and what is still open

This replaces `docs/HANDOFF.md`, deleted 2026-09-17: a handoff that opens with a war story and a list
of things that went wrong reads as instability to anyone arriving cold, and everything load-bearing
in it is either recorded at the point of use (`PROVENANCE.md`, `docs/provenance/artifacts/MANIFEST.md`,
`ERRATA_FORMULAS.md`, `VENUE_DECISION.md`) or is an open item, listed at the bottom of this file.

---

## 1. Which scripts are the pipeline, and which are scratch

`scripts/` holds 88 Python files. Three kinds, and the filenames do not distinguish them:

| kind | how to recognise it | example |
|---|---|---|
| **Pipeline** — produces a number the paper quotes | named for the quantity, documented, listed in `PROVENANCE.md` | `exact_nbody_sampled.py`, `error_law_bound.py`, `sweep_multipole_order_tidal.py`, `eval_vjp_error.py`, `benchmark_memory.py`, `scaling.py` |
| **Check** — produces no number, asserts something about the tree | `_check_*.py`, `audit_*.py` | `_check_tex.py`, `_check_md.py`, `audit_table_sources.py` |
| **One-shot** — already applied, kept as a record of an edit | leading `_`, and its docstring says "one-off" | `_rename_theorem.py`, `_strip_provable.py`, `_retag_*` (absent, see §3) |

The authoritative script → number map is `docs/PROVENANCE.md`, not this file. If a number matters,
look it up there.

## 2. Running the checks — three of them need context a fresh clone does not have

```bash
python scripts/_check_tex.py paper.tex          # source + compiled log; needs a build first
python scripts/_check_md.py README.md covering_letter.md
python scripts/_paper_integrity.py
python scripts/check_version_consistency.py
python scripts/audit_table_sources.py
python scripts/_check_encoding.py
```

**Expected failures in a working checkout, none of which mean the repository is broken:**

* `scripts/_check_release_complete.py` — **exit 1, "N file(s) would be missing from the release".**
  It asserts that everything on disk is tracked by git. That is false in any working tree by
  construction (`.venv/`, `.pytest_cache/`, `outputs/`, `data_cache/` are all untracked and large),
  and the script's own docstring says so: "In a fresh clone this check passes trivially... The failure
  mode lives in the *build directory*". It is a **release-build** tool, not a repository check.
* `scripts/_check_export_links.py` — **exit 2, usage.** It takes the export directory as an argument
  and prints its usage. Nothing is wrong.
* `scripts/_check_tex.py` — prints `log: ABSENT` until `tectonic -X compile paper.tex --keep-logs`
  has been run once. The source-only ref/label comparison cannot see a reference that fails only at
  TeX time, which is a defect this repository has already shipped once.
* `scripts/check_version_consistency.py` — **fails in a fresh clone until the derived file exists.**
  It compares `paper.tex` against `paper_icml.tex`, and the latter is *generated* and no longer
  tracked (it is one command away: `python scripts/make_icml_version.py`). Generate first, then check.
  This is deliberate: the derived file is a format, not a submission, and tracking it meant a
  meaningless binary diff on every commit.

## 3. Open items

1. **The release builder is not in the repository.** `_check_export_links.py` and
   `_check_release_complete.py` both reference `_retag_and_rebuild.py`; it is neither in the tree nor
   on the author's disk. Its `EXPECTED_ABSENT` exclusion list therefore has no source of truth, and
   **which files the eventual public repository contains cannot be determined from this repository.**
   Either the builder is committed or the exclusion list is written down.
2. ~~**The cost tables are pre-D8 and their artifacts are uncommitted.**~~ **CLOSED 2026-09-17.** The
   forward-pass time, the opening-angle error curve and the peak-memory ladder were all re-measured
   post-D8 on the A800 box, with the box source verified byte-identical to the local checkout by
   `md5sum` before the run; `paper.tex` §"Accuracy–cost scaling", the Conclusion, and Appendix B
   (`app:scaling`, `app:tables`, `app:memtable`) now quote the post-D8 numbers, and `PROVENANCE.md`
   keeps the pre-D8 table beside them. Three numbers changed materially and are now in the text:
   growth `20.25× → 47.79×` (A800; `26.68×` on CPU), memory uncapped at 2.3M
   `11.79 GB → 71.42 GB` (and it fits an 80 GB device only under `expandable_segments:True`; the
   default caching allocator OOMs), and memory capped `3.78 GB → 11.35 GB`. **What this exposes:**
   the pre-D8 `20.25×` was an artifact of the *defective* tree, which admitted fewer far
   interactions and was therefore cheaper — the geometry fix bought accuracy (`9.6×` on the
   opening-angle curve) by paying cost (up to `16.4×` at N=20k). Two caveats recorded rather than
   buried: the gate check prescribed by `GPU_RERUN_CHECKLIST.md` §5.4 **did not run** on the box
   (missing `data_cache/`), and one box file named `scaling_postd8_box.json` was in fact the *pre-D8*
   curve and has been renamed. Both are documented in `PROVENANCE.md` §2.
3. **The O(N log N) evidence rests on a non-self-similar family.** The scaling harness generates
   clouds at a fixed `box_len` (100.0) with `grid_n=32`, so density rises with `N`; the far-interaction
   count grows 71× while `N` grows 20×, against an O(N log N) reference of 28.67×. As of 2026-09-17
   the manuscript **no longer quotes a complexity class** and states this as a limitation instead
   (`paper.tex` §"Discussion and Limitations"). **The fixed-density re-run this item asked for has now
   been done**: `scripts/scaling_fixed_density.py` scales linear size, grid and `N` together
   ($N = 10^3\to512\times10^3$, box 100→800, density fixed) and over that **512×** range the
   forward-pass time grows **1000.85×** against **974.38×** for O(N log N), **512×** for O(N) and
   262144× for O(N²) — i.e. within **3%** of the N log N reference. Artifact
   `outputs/scaling_fixed_density_postd8.json` + `.log`; the numbers are in `README.md` §"Forward-pass
   time". Two caveats kept there: the smallest rung is overhead-dominated, and the interaction list
   per query node grows 3.88× rather than the 1.68× a pure log N would give. **What is still open is
   the manuscript**: `paper.tex` does not yet quote this run, so its limitation paragraph now
   understates what we have measured. Folding it in is the remaining work.
4. **The data-availability SWITCH is undecided.** `paper.tex` carries three mutually exclusive
   clauses, all commented out, under the note *"Until a clause is chosen, no availability promise is
   made in the text"*. **The repository is private**, so clause (a) — "the repository is public at its
   URL" — is not true as written until it is either made public or reworded. Exactly one clause must
   be selected and the others deleted before submission.
5. **`docs/ERRATA_FORMULAS.md` OPEN-1** — the θ-power reference "classical 3.0" in `PROVENANCE.md`
   has neither derivation nor citation. It no longer appears in the paper, so this is a
   repository-level provenance gap.
6. **`docs/ERRATA_FORMULAS.md` OPEN-2** — A3 bounds the remainder with the cell's geometric size
   $R_c$, but the expansion is about the **centre of mass**, so the length that enters is
   $a_c=\max_b|y_b|$. `app:secondorder` states the dilation explicitly; A3 does not. Use one notation.
7. **The covering letter's date** reads 2026-09-15, when it was rewritten, not when it will be sent.
8. **`.gitignore` line 51 is a bare `*.log` with no exception**, so every log placed in
   `docs/provenance/` is untracked and invisible to `git status`. That is the rule that silently
   dropped 32 provenance logs from a release once; `_check_release_complete.py` detects the loss after
   the fact rather than preventing it. A blanket negation is **not** safe as things stand — a first
   attempt at one immediately staged the withdrawn-campaign logs, which are byte-indistinguishable by
   path from the good ones. Those were moved out of the repository on 2026-09-17, which unblocks the
   narrow version of the fix.
9. **`v1.2-paper`** resolves to the last number/manuscript commit, not to whichever documentation
   commit happens to be tip. Any new tag must preserve that property.
10. **ApJS publication-charge tier** unverified, and a waiver may need requesting
    (`docs/VENUE_DECISION.md`).
11. **Two overfull boxes** remain: `appendices.tex` (≈48 pt, an unbreakable `\texttt{outputs/...}`
    path) and `paper.tex` (≈9 pt). Cosmetic, but the 48 pt one is visible in print.
