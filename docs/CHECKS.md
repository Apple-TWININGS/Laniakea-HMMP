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

  **Build the PDFs with tectonic, and pin the bundle.** MiKTeX's `pdflatex` does *not* build this
  manuscript: it has no `aastex631.cls` (the `aastex` package on CTAN/MiKTeX now ships 7.0.1, a
  different class), and even for the ICML build, which needs no AAS class, it produced a different
  document — 32 pages against tectonic's 34 — because the bundle's LaTeX kernel is older than
  MiKTeX's. The recorded counts (**39** pages `paper.pdf`, **34** `paper_icml.pdf`) are tectonic's.
  The bundle tectonic used is cached at
  `%LOCALAPPDATA%\TectonicProject\Tectonic\cache\bundles\hashes\default_bundle_v33.tar`; build with

  ```powershell
  tectonic -X compile paper.tex       --keep-logs -b https://relay.fullyjustified.net/default_bundle_v33.tar --only-cached
  tectonic -X compile paper_icml.tex  --keep-logs -b https://relay.fullyjustified.net/default_bundle_v33.tar --only-cached
  ```

  `--only-cached` keeps it off the network and stops a newer default bundle from silently changing
  pagination. (This was reconstructed the hard way on 2026-09-25, when `tectonic.exe` was absent from
  the machine and the failed `pdflatex` attempt overwrote `paper.log` — the only surviving record of
  the real engine was a backup log whose header lacked the `This is pdfTeX` banner. Keep `paper.log`.)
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
   count grows 71× while `N` grows 20×, against an O(N log N) reference of 28.67×. The fixed-density
   re-run this item asked for **has now been done and is in the manuscript** (2026-09-18):
   `scripts/scaling_fixed_density.py` scales linear size, grid and `N` together and over that 512×
   range the forward-pass time grows **1000.85×** against **974.38×** for O(N log N), i.e. within 3%.
   `paper.tex` §"Accuracy--cost scaling" and §"Discussion and Limitations" now quote it, and the
   limitation is restated as a property of the *original* benchmark rather than as a missing
   measurement. Artifact `outputs/scaling_fixed_density_postd8.json` + `.log`. **Closed.**
4. **The data-availability clause is CHOSEN; the repository is not yet public.** Clause (a), the
   public repository, was selected on 2026-09-18 and is written into `paper.tex` as a
   `\section*{Data Availability}`. **The repository is still private**, so that paragraph is
   currently false, and it is flagged in the source with a `*** BEFORE SUBMITTING ***` note.
   Before submitting, either flip the repository public (a one-line GitHub setting) or replace the
   paragraph with clause (b) anonymized-supplementary or (c) on-request. Shipping it as-is would
   recreate exactly the defect the covering letter was corrected for on 2026-09-15.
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
9. **`v1.3-paper`** resolves to the last number/manuscript commit, not to whichever documentation
   commit happens to be tip. Any new tag must preserve that property.
10. **ApJS publication-charge tier** unverified, and a waiver may need requesting
    (`docs/VENUE_DECISION.md`).
11. **One overfull box remains, and it is cosmetic.** The three path-induced ones are fixed: a
    72-character `\texttt{}` artifact name was overflowing by **123 pt (12 characters into the
    margin)** and two shorter paths by 48 pt and 32 pt. TeX cannot hyphenate `\texttt` and will not
    break at `\_`, so each now carries an explicit `\allowbreak` at chosen points. What is left is a
    9 pt overfull in the front matter of `paper.tex` (line 78, the Introduction heading line), which
    is cosmetic and **not investigated** — whoever chases it should check whether `lineno` is
    responsible before editing any prose.


12. ~~**The operator's name is still `Laniakea`, and the review says it misleads.**~~ **SETTLED
    2026-09-22: the name stays, with the one-sentence disambiguation.** We first renamed the operator to
    `Diff-BH` (commit `914bed6`) and then reverted it, because the reviewer offered *either* remedy --
    rename it, or say in one sentence what it has to do with the cluster -- and the second costs
    nothing. Renaming the paper while the code kept `laniakea_hmmp` replaced one mismatch with another;
    renaming the code too would have invalidated every revision tag and the paths in ~190 committed
    logs. `paper.tex` section 1 now states plainly that the name is the operator's, inherited from a
    predecessor project, and that it has nothing to do with the Laniakea Supercluster; `README.md`
    carries the same in its Naming section. **The published name is Laniakea-HMMP throughout.**
13. **The acknowledgements are still commented out** (`\iffalse ... \fi` in `paper.tex`) with
    `[AUTHOR-TO-FILL]` placeholders, pending the real author names and funders. Unlike the ICML
    double-blind draft this is permitted now, so it is plain unfinished business rather than policy.
    **Awaiting text from the author.**
14. **Three self-certification numbers were untraceable and have been replaced.** The artifacts they
    cited (`outputs/selfcertify_order_operator.json`, `outputs/selfcertify_surplus.json`,
    `outputs/selfcertify_operator.json`) are in neither the repository nor git history, so
    `tab:surplus` and both rows of the §4.4 table had no committed source. A 30-run sweep over four
    tree sizes (7,680 nodes) is now committed and is what the paper quotes. The old `3.5e7` worst
    case is **not reproduced** (worst node in the sweep: `8.5e5`) and has been demoted out of the
    abstract into `PROVENANCE.md` §6b. **Open: recover the original run or declare it lost.**
    The same sweep also corrects a first reading of it: the bar is roughly *honest at the median*
    (median-of-medians 0.59) and it is the tail that fails.
15. **The bibliography is a hand-written `thebibliography` list**, which AASTeX 6.3.1 accepts.
    Converting to `\bibliography{}` + a generated `.bbl` would mean building a `.bib` from the 17
    entries and putting `bibtex` in the build; not done, because it risks a working build for a
    formatting preference. **Author's call.**
16. ~~**`v1.3-paper` must be created on the commit that carries these numbers.**~~ **DONE
    2026-09-18.** `v1.3-paper` is annotated, pushed, and resolves to `2f73958` (the manuscript
    commit, not the documentation commit on top of it), which is the property `v1.2-paper` had. Its
    tag message is the release note: what moved since `v1.2-paper`, the three disclosures, and the
    doctrine. `v1.2-paper` remains valid for everything except the post-D8 cost tables, the real-data
    order-shift numbers and the real-data gradient experiment, and both readers are told so.

17. ~~**The crossover between the tree and the direct sum is bracketed but not measured.**~~ **DONE
    2026-09-22.** `scripts/measure_crossover.py` chunked the brute-force sum over source rows, which is
    all that was ever needed to push the comparison past the harness's `N=3000` cap to `N=16,000`. The
    tree becomes the cheaper full-field method at `N` ~ 6,000-8,000 on CPU, and the sampled reference
    (`Q=2048`) becomes the cheaper reference at `N` ~ 1,060. Two runs, same brackets. In `paper.tex`
    section "Accuracy--cost scaling" and `README.md`. **Not a GPU measurement**: the A800 was retired once
    no GPU-only measurement remained, and both crossovers are hardware-dependent (a GPU moves them to
    smaller `N`), which the paper states.
18. **E7 is finished, and its answer is negative in the useful direction.** The one-order constant
    `C = 1/min K` that the repository has quoted with "0 violations in 900 samples" since 2026-09-14 was
    fitted on the same samples it was checked against, so it could not fail. Calibrated on nine cell
    geometries and tested on the tenth it is violated by the **spherical shell** (13/90 samples, `C`
    forced up 2.34x tidal / 4.38x force), while a fresh seed transfers cleanly. `paper.tex` appendix
    `app:percell` now reports the constant as per-family rather than universal. The E7 specification
    document's status header had said "not yet run" for eight days after the experiment ran — fixed,
    with the lesson recorded there: `docs/README.md`'s index quotes each document's own self-reported
    status, so a stale self-report propagates silently.

19. ~~**No particle-mesh (PM/FFT) baseline exists anywhere in the repository.**~~ **DONE 2026-09-22.**
    `scripts/eval_pm_baseline.py` implements the standard cheap cosmological solver (CIC deposit ->
    FFT Poisson -> finite-difference gradient -> CIC read-out), validated against an analytic smooth
    mode (`scripts/_diag_pm_smooth.py`: `2e-4` at `k dx`=0.10, with the `(k dx)^2` signature). Result:
    the mesh is ~2 orders of magnitude cheaper and **not competitive on this operator's contract** —
    18% force error and 78% tidal error at 2.3M/256^3 against the tree's 0.28% and 3.2%, and refining
    the mesh 16x barely moves either. Reported in Appendix K and section 4.6.
20. **NEW, and the most consequential thing the PM work turned up: the operator has no periodic
    boundary conditions.** No image handling exists anywhere in `models/`; the CAMELS positions are
    wrapped into the box, the images are simply absent. In that box the field of the mean density (the
    `k=0` mode a periodic solve drops) is **2.3x the peculiar field**, so the isolated convention's
    total is dominated by a term production cosmology codes do not carry. The gradient of that term is a
    constant isotropic tensor, so the tidal results and the bound are unaffected, but the force is.
    Disclosed in `paper.tex` section 4.6 and in the README. **Open: whether to implement periodic
    images**, which would change every at-scale force number in the paper and is therefore a scope
    decision rather than a bug fix.
21. **A convention trap worth knowing before anyone re-runs the mesh comparison.** Measuring *periodic*
    PM against an *isolated* reference reports 98% error where the mesh is responsible for 18%: 80
    points of it are the dropped `k=0` mode. And the obvious way to compute that mode's field,
    `(4 pi G rho/3) r`, is the **sphere** formula; this box is a cube, where it is 8% wrong. The
    summation is in `scripts/_diag_pm_peculiar.py`. Both wrong versions were written and discarded
    during this experiment; they are recorded in `PROVENANCE.md` rather than deleted.

22. **PowerShell\'s \Tee-Object\ writes UTF-16LE, and it has now produced invalid log files twice.**
    Six committed \.log\ files began with a 0xFF byte and were caught by \_check_encoding.py\ — which is
    the gate doing its job on files added minutes earlier, both times. The content was fine and was
    re-encoded rather than re-run. **Do not use \Tee-Object -FilePath\ for logs in this repository**:
    redirect with \> file\ (also UTF-16LE in PS5) plus an explicit conversion, or better, have the
    script write its own log. The gate catches it, so nothing is lost, but the round trip is avoidable.

23. **Whether to implement periodic images: measured, and the answer is "not for this paper".** The
    companion measurement is `outputs/isolated_convention_penalty.json` (script
    `scripts/_diag_isolated_convention.py`). Three reasons, in order of weight.
    (a) It is not a bug fix but a **new method**: pairing the tree's near/far split and cached
    interaction list with a periodic long-range solver plus a matching short-range correction is
    tree-PM, with its own validation, and it would change every at-scale force number.
    (b) It would force a **change of statistic**: with the background removed, a per-node *relative*
    force error is taken against a field whose median magnitude is `9.1` against the background's
    `47.3`, so the paper's force rows would have to move to a norm-based statistic -- breaking
    comparability with every other force row and with the k-NN and PM baselines.
    (c) **No claim is invalidated**: the bound is a per-interaction statement, the order-shift results
    are relative comparisons, the accuracy and cost tables use one convention on both sides, and the
    convention is disclosed with its size.
    **What was needed was the disclosure**, which is now in `paper.tex` section 4.6 in both halves: the
    size of the term (`2.3x` the peculiar field) and why the force numbers cannot be re-expressed.
24. **Tag policy, settled so the churn stops.** A revision tag is bumped **when a number or an artifact
    in the paper changes**, not for prose: the appendix's claim is that the reported *numbers* were
    produced from the tagged state, and a wording change does not touch that. v1.6-paper therefore stays
    the cited tag through prose-only edits such as item 23's, and the next bump is the next measurement.
    **`v1.7-paper` is that next bump**, and it is a textbook application of the rule: `tab:vjp` was
    re-measured at 15 seeds (item 28), so the amplification maximum moved from `0.77` to `0.76` and
    three medians moved with it. Prose fixes made in between -- the 0.78→0.77 rounding correction, the
    `p{=}0` scope qualifier, the pointer repairs -- did **not** bump the tag, exactly as this item says.

28. **`tab:vjp` was re-measured, because its summary and its logs did not agree.** While repairing the
    pointer index (`_check_provenance_paths.py`) two facts surfaced together: the pre-fix 90-run E3
    sweep has no surviving artifact at all (its committed p0 summary is an empty stub, `n_files: 0`;
    no log in `docs/provenance/` contains its values; the sessions show `summarize_e3.py` never ran),
    and the *current* 12-seed summary does not reconcile with the 48 per-run logs committed beside it
    in the same commit -- re-summarising those logs gives **104 of 144 differing values** at 1 %
    (`scripts/_verify_e3_from_logs.py`). The per-run JSONs that would adjudicate are gone: not on the
    boxes (three checked), not in their trash, not in the session archive, not on the external drive
    (a whole-volume name search found none of them).
    So the table was **re-measured rather than adjudicated**: 60 runs on the current code,
    `N=10^5`, `Q=256`, `max_leaf=8`, synthetic cloud (content hash `84dcab6c…`), seeds 0-14, criteria
    `center`/`com`, θ=0.50/0.70, CPU, torch 2.8.0 -- 60/60 exit 0 in 95 s, parameters recorded in
    `e3_sweep_postd8_15seed_MANIFEST.json`, artifacts in
    `docs/provenance/e3_sweep_postd8_15seed/` (60 files) and
    `docs/provenance/artifacts/e3_sweep_postd8_15seed_summary_p{0,1}.json`.
    The consistency check is that the re-measurement behaves as §4.7 says a re-measurement should:
    **every maximum reproduces to a few per cent** while the medians move within the documented 30 %
    platform spread, and every qualitative claim survives (amplification below one in all four cells,
    0 failures in 60 runs, `cos >= 0.999992`). `scripts/_check_vjp_table.py` now checks the printed
    table against the new artifact and reports zero disagreements.
    Two lessons recorded because they cost real time: `eval_vjp_error.py` printed a hard-coded
    `[camels]` header regardless of `--npz`, which sent me hunting for a wrongly-labelled input that
    was never wrong (the input is identifiable from `L (exact)`, which matched the synthetic cloud to
    six digits); and my first verifier's absolute tolerance (`5e-4`) was larger than the gradient
    errors themselves (`~1e-4`), so it passed every small quantity and manufactured a headline about a
    single field. A tolerance wider than the signal is not a tolerance.

    **The 104/144 was then explained, and a claim of mine withdrawn.** The 48 logs were traced to the
    tree that produced them -- `/root/autodl-tmp/Laniakea-session/` on the old instance, `eval_vjp_error.py`
    dated 2026-09-13 09:56 and `barnes_hut.py` dated 12:59, both before the logs' 17:13. Run there with
    its own stack (Python 3.10.8, torch 2.1.2+cu121, numpy 1.26.3) it reproduces the logs **digit for
    digit**, seed by seed, at (`center`, θ=0.50) for seeds 0-2, on all three of gradient error, per-node
    tidal error and amplification. The diff against this repository is **three lines, all docstring
    references** to a renamed document; `gravity.py` is byte-identical. So the disagreement is the
    **runtime stack**, not the code -- exactly the sensitivity §4.7's precision paragraph already
    describes -- and three stacks give amplification maxima of `0.7747107442010578` (local, the summary's
    source), `0.758` (old instance, the logs) and `0.757516` (this re-run). Two agree; the local one is
    2.2 % high; `0.76` is the two-consistent-stacks value.
    I had concluded the opposite -- "a code state that is no longer reachable" -- and that was wrong. It
    is recorded here rather than deleted because the path to the error is instructive: a
    flag-search (`--legacy-geometry` making things 18x worse) was read as evidence that the state was
    unreachable, when the correct reading was that the flag moves the geometry in the wrong direction
    because the logs already had it fixed. **Absence of a reproducing configuration is not absence of a
    reproducing code state**; the check that settled it was running the other tree, not varying flags on
    this one.

25. **The ML-venue question is answered and recorded, so it stops being re-asked.**
    `docs/NEXT_DIRECTIONS_ML.md`: the periodic-boundary / tree-PM line is **not** an ICML direction
    (40-year-old scheme, no ML content, and the evaluation would need a learning task of exactly the
    kind that was ill-posed here before -- `PROVENANCE.md` 3.0 / D1c), and its home is a domain journal.
    Four ML directions are listed with the first falsifiable experiment for each; none should start
    before the ApJS submission is out, and all of them are gated on a well-posedness check modelled on
    `scripts/density_target_circularity.py`. **No action now**; this item exists so the conclusion is
    on disk rather than in a conversation.

26. **The abstract word limit is checked against the PDF, and measuring it wrong is easy.**
    ApJS caps the abstract at 250 *typeset* words, which is not the source count
    (`scripts/_check_tex.py` prints the source count and labels it as not the AAS count; it currently
    reads 240). `scripts/_measure_abstract_words.py` measures the built PDF instead, and exists
    because the first two hand measurements of this number were both wrong:
    * the keywords line was counted as abstract text, because the end-of-abstract marker was searched
      as `Key words` while AAS typesets `Keywords:`;
    * the whole document was not searched at all -- the string search ran over the first two pages, the
      pages the abstract is on, so `Hessian` read as **0 occurrences** in a PDF that contains it in the
      body. A count over a slice is a count of the slice.
    With both fixed: **234** typeset words, under the limit, and `Hessian` occurring 3 times (the
    definition in Sec. 3 plus two unrelated uses -- a quoted phrase in Appendix H and a solid-harmonic
    remark in Appendix C). Note also that a case-insensitive count of that word reads 5, because
    `scripts/_hessian_constant.py` is named in the appendices; the check is case-sensitive on purpose.
    Hyphenation matters for the word count too -- a two-column PDF breaks `Hes-`/`sian`, so count on
    de-hyphenated text.

27. **`docs/PROVENANCE.md` §2 does not pass its own pointer test, and it is a diagnostic rather than a
    gate on purpose.** `scripts/_check_provenance_paths.py` extracts every backticked repository path
    from that file and reports the ones that do not exist: currently **17 of 175** on a working tree
    where `data_cache/synthetic_n200000.npz` has been rebuilt, **18** on a fresh clone (it was 29 of 163
    when the scan was written). That difference is not a bug: the count depends on whether gitignored
    *inputs* have been regenerated locally, so the number is only meaningful next to the working tree it
    was measured on. Two of the original ones were the `tab:exact` rows and are **fixed**
    (they named `outputs/exact_nbody_fixed.json`, which exists neither on disk nor in git; the values
    are in `docs/provenance/artifacts/exact_nbody_fixed.json`). Four more were repointed in bulk on
    2026-09-25 -- `multipole_order_sweep_fixed`, `..._original_repro`, `..._tidal_fixed` and
    `e3_sweep_summary_p0` now name their `docs/provenance/artifacts/` copies, each after confirming the
    file *holds the quoted value* rather than merely matching the name. That confirmation changed one
    earlier verdict: `multipole_order_sweep_tidal_fixed.json` was reported as not containing `1.773758`,
    but it stores `1.7737576488877143`, so the earlier check compared the rounded string against the
    stored float and produced a false negative.
    **Two corrections to the numbers this item used to carry, both of them mine.** (a) A commit
    message claimed the count fell to 12 after the `e4` recovery; it did not, and the "12" was wrong --
    the checker at the time could not expand `{0..4}` ranges, so `e4_seed{0..4}_...` kept being reported
    as broken although the ten files were present. The checker now expands numeric ranges (the same
    limitation had been silently inflating every count in this item). (b) The count went 29 → 26 (after
    `hessian_constant.log` and the `tr_2M3_15M` recasting) → 23 (after ten `e4` JSONs and four campaign
    logs) → **18** (after the four repoints). A count in a document has to be re-derived when the tool or
    the file changes, or it becomes its own kind of stale number.
    The checker also now carries a small `HISTORICAL` set for paths written down *because* they do not
    exist -- the `tab:exact` repair note names the dead path it replaced. Flagging that would punish the
    disclosure; removing the path would make the note uncheckable.
    The remaining ones fall into these classes, and repairing them in bulk would be wrong:
    * **Mechanically repointable** -- an `outputs/...` path whose committed copy lives in
      `docs/provenance/artifacts/` (`multipole_order_sweep_fixed.json`,
      `multipole_order_sweep_original_repro.json`, `multipole_order_sweep_tidal_fixed.json`,
      `e3_sweep_summary_p0.json`, and a second `exact_nbody_fixed.json` reference this item previously
      missed). `outputs/` is gitignored *and* partially tracked (172 of its 310 files are in git), which
      is how the two path families drifted apart.
    * **Deliberately uncommitted** -- `data_cache/` (gitignored by design) and runs the file itself
      labels "on instance only, not pulled". A gate here would be permanently red.
    * **Was a judgement call; it is closed.** One row was held open because
      `multipole_order_sweep_tidal_fixed.json` had been reported as not containing `1.773758`. It does:
      the file stores `1.7737576488877143` under `ratio_rel_times_theta_mean_tidal`, and the original
      check compared the *rounded* string against the stored float. The row is repointed and this class
      is now empty. The lesson stays because it runs both ways: checking contents is what makes a repoint
      safe, and here a content check had to be *redone properly* before the file could be trusted -- a
      filename match is not proof, and a failed string match is not disproof either. (This bullet used to
      contradict the paragraph above, which had already called the same row a false negative; two
      statements about one row is how a resolved item keeps looking open.)
    Also open from the same pass: the **pre-D8** `tab:exact` row (`0.021419`, cosine `0.999771`) has
    **no** surviving artifact anywhere in the tree. It is now marked *artifact not retained* rather than
    attributed to a file that does not hold it -- `outputs/exact_nbody.json` is a *different*, older run
    (`0.019234766448254722`, cosine `0.9998151063919067`) and cannot stand in for it.
    **`docs/RERUN_MISSING_ARTIFACTS.md` is the recovery plan** -- producer script and cost class per
    artifact, the rules a re-run must satisfy before it may replace a pointer, and the record of the
    box trip on 2026-09-25 that proved the rented instance could not supply any of them (466 files
    inventoried, the 27 names hunted by name, two hits and neither usable).

