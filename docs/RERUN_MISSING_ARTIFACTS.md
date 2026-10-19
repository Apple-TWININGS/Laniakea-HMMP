# Re-running the 27 artifacts that `docs/PROVENANCE.md` names but cannot show

**Status: plan, not done.** Written 2026-09-25 after a reviewer noticed that the provenance index
points at files no reader can open. It records what is actually missing, what produces it, and the
rules a re-run has to satisfy before it is allowed to replace a dead pointer.

The user's constraint: whatever comes back goes **into this repository** — `outputs/` for the run,
then the committed copy under `docs/provenance/artifacts/`. No second directory, no parallel tree.

---

## 1. First, the trip that was already made, so it is not made twice

`scripts/_check_provenance_paths.py` reports 29 unresolvable repository paths out of 163 in
PROVENANCE.md (two of them, the `tab:exact` pair, were fixed immediately and are not in this list).

A CPU-only instance (`connect.nma1.seetacloud.com:45932`, 112 cores, 1 TB RAM, 30 GB overlay) was
inspected on 2026-09-25 for the missing files. **It cannot supply them.** What is there:

| Location | Contents | Verdict |
|---|---|---|
| `/root/autodl-tmp/Laniakea-session/outputs` | 322 entries, 1.5 MB, dated Sep 13 | an *older, different* artifact set (the withdrawn ML campaign era) |
| `/root/autodl-tmp/outputs` | 60 entries, 356 KB | same era |
| `/root/autodl-tmp/Laniakea-HMMP/outputs` | empty | — |
| `/root/autodl-tmp/.Trash-0/files/Laniakea-HMMP{,1,2,3,4}` | 5 deleted copies, ~9.6 MB total | none of the 27 names occur in any of them |

466 files were listed in total; a name-by-name hunt for the 13 most important missing files found
**two**: `e3_sweep_summary_p0.json` (already committed here) and `dist_h128_100ep.json` (from the
**withdrawn** campaign — not usable). The A800 instance that produced the missing artifacts is gone.

### The archived agent sessions were searched too, and they do not help either

The screenshots the author remembered are real: three archived DSH sessions titled 拉尼亚凯亚 under
`D:\Users\wangx37\Documents\大模型\论文\拉尼亚凯亚`, carrying **207, 207 and 203 image attachments**
between them (the whole store holds 3,426 images across 55 sessions with images). But their date
ranges settle the question before any of them is read:

| session | date range | images after 2026-09-12 |
|---|---|---|
| `cc3b2b7e…` | 2026-08-25 … 2026-09-12 | 0 (ends the day the paper work starts) |
| `7a04ca87…` | 2026-08-25 … 2026-09-12 | 0 |
| `07cf07d8…` | 2026-08-25 … 2026-09-17 | **4** |

The 27 artifacts were produced between 2026-09-12 and 09-18, i.e. almost entirely *after* the window
these sessions cover. Of the four screenshots inside it, three are from 2026-09-12 and are wide
terminal captures from the multipole-order-sweep day (`docs/PROVENANCE.md` §4.2b), whose artifacts are
already committed; the fourth is a 47 KB capture attached to the question "这个是无卡模式的… 有2卡
要开吗？". None of them shows a missing artifact's output.

Two mechanical notes so this is not re-derived: titles live at `data.title` (not top level) in the
`session/title` records; images appear as `data.content[].attachment.attachmentId` =
`sha256:<64 hex>`, and the blob is `~/.dsh/attachments/v1/objects/<first two hex>/<full hex>`. This
agent cannot read them either — it declares no image input and the machine has no vision provider
configured for `modlens` — so "just look at the screenshot" is not an available step here. The four
paper-era captures were copied out to `%TEMP%\laniakea_shots\` for a human to eyeball.

So: recovery from a personal hard disk, or re-running. This document is the re-running half.

## 2. What produces what

Verified by `scripts/_map_artifact_to_script.py`, which greps the scripts for the filename rather than
guessing. Cost classes are honest descriptions, not measurements.

| Missing artifact | Producer | Notes / command | Cost |
|---|---|---|---|
| `outputs/hessian_constant.log` | `scripts/_hessian_constant.py` | pure arithmetic, no RNG, no data; `python scripts/_hessian_constant.py > outputs/hessian_constant.log` | instant |
| `outputs/error_law_bound.json` | `scripts/error_law_bound.py` | `--n-particles 2000` default; no data file needed | minutes |
| `outputs/selfcertify_surplus.json` | `scripts/selfcertify_surplus.py` | `--n-particles 1200` default | minutes |
| `outputs/selfcertify_operator.json` | `scripts/selfcertify_operator.py` | `--n 20000 --n-query 4096` | tens of minutes |
| `outputs/selfcertify_order_operator.json` | `scripts/selfcertify_order_operator.py` | `--n 2000 --n-query 256` | minutes |
| `outputs/e3_sweep/s{0..14}_th{0.5,0.6,0.7}_{center,surface}.json` | `scripts/eval_vjp_error.py` | 90 runs; needs `data_cache/synthetic_n200000.npz` (see §4) | ~1–2 hours single core, minutes on the box |
| `outputs/e3_sweep_summary_p{0,1}.json` | `scripts/summarize_e3.py` | derived from the 90 runs above | instant after the sweep |
| `outputs/vjp_e3_eqm_n100000_th0.7_{center,surface}.json` | `scripts/eval_vjp_error.py` | equal-mass control; needs the equal-mass cloud variant | minutes |
| `outputs/vjp_n100000_prefix_bug.json` | `scripts/eval_vjp_error.py` | **the bug's before-state.** The bug (denominator computed once at `p{=}0` outside the order loop) has been fixed, so this needs the pre-fix code path deliberately re-introduced, not a flag | minutes, but it is a code change |
| `outputs/exact_nbody_legacy_center.json` | `scripts/exact_nbody.py` | `--legacy-geometry --opening-mode center`; N=2000 | seconds |
| `outputs/e4_seed{0..4}_fixed_n2300000_q2048.json` (+ the `_quad` series) | sampled-validation driver | 10 files, needs `data_cache/camels_2M3.npz` | the expensive row |
| `data_cache/synthetic_n200000.npz` | `scripts/make_synthetic_npz.py` | **not missing, and never was in the repository.** `data_cache/` is gitignored (`.gitignore:26`) and has **0 tracked files**, so a generated input cache is absent from every clone by construction. The command is in `docs/PROVENANCE.md` (`--n 200000 --grid-n 128`), the generator is deterministic given `--seed` (default 0), and it takes seconds. The one real gap is the *check*: PROVENANCE pins it by `pos_sha256 84dcab6c…`, eight hex characters of sixty-four, so a rebuild can only be verified against a truncated hash | seconds — regenerate, then record the full hash |

**Why the two entries above are not recoveries but rebuilds:** a pointer into `data_cache/` is a pointer to *input*, and inputs are regenerated rather than archived. Confusing the two is what produces "missing artifact" reports for things that were never supposed to be committed.

**Not on this list on purpose, and the reason is narrower than it looks:** `outputs/dist_h128_100ep*.json`.
The `dist_*` family is the density-reconstruction campaign, and its node features contained the
regression target (`docs/PROVENANCE.md` §3.0/D1: `x[:,0] = log1p(true_density)` is bit-identical to the
target, so a model that copies feature 0 scores MSE 0), which makes **every MSE in that family
unciteable**. But §1 of the same file is explicit that this particular run is "still usable as evidence
rather than as a result": it is fully attributable, and **its seed-spread statement survives** even
though its MSE is not comparable to anything. So the correct statement is not "must never be
regenerated" — an earlier revision of this paragraph said that and it was too absolute. The correct
statement is: it is excluded from the *recovery* list because recovering it would recover numbers
nobody may cite; if it reappears it stays WITHDRAWN and never becomes LIVE; and re-running the campaign
is possible but would not restore the claim, for a reason more specific than the leak (§3.0b: the target
is a deterministic function of the input, so the task is circular; and the leak-free control shows no
configuration where the operator wins both MSE and the power spectrum). That re-run is a different
paper's decision, not this one's.

## 3. The rules a re-run must satisfy before it replaces a pointer

1. **Reproduction, not replacement.** These numbers are already in the manuscript. A re-run is
   acceptable only if it reproduces the committed summary to the printed precision. If it does not,
   the honest outcome is to keep the "artifact not retained" marking — not to overwrite a number with
   a different one and call it provenance.
2. **Medians are platform-sensitive; maxima are not.** `docs/PROVENANCE.md` §4.3 records a re-run of
   an identical configuration on a second platform moving the 12-seed median by 30 % and the maxima by
   a few per cent. So compare the *maxima and the qualitative claims* strictly, and treat a median
   shift as expected rather than as a failure.
3. **Every adopted artifact goes in twice:** the run output stays in `outputs/`, and the committed
   copy goes to `docs/provenance/artifacts/`; then the PROVENANCE row is repointed at the committed
   path. That last step is what actually retires the dead pointer — a file in `outputs/` alone does
   not, because `outputs/` is gitignored and partially tracked (172 of 310 files are in git).
4. **`git status` before staging.** A `git add -A` here would sweep in whatever else is on disk.

## 3b. Recovery beat re-running, and the re-runs proved why that matters

Two events on 2026-09-25 settled the method question, and the second one is the reason rule 1 above is
not academic.

**Recovery, exactly.** The ten `e4_seed*` artifacts were not re-run — they were parsed back out of the
run logs, which print the JSON before writing it (`scripts/recover_from_logs.py`). The parser was first
validated against four `exact_sampled_*` logs whose outputs are already committed (field-for-field
match), and the recovered set then reproduced the documented `0.02434 ± 0.00029` / `0.13812 ± 0.00236`
/ `0.01601 ± 0.00026` / `0.10041 ± 0.00118` to every printed digit. See `docs/PROVENANCE.md` §4.3 E4.
So for any artifact whose producer printed its payload, the log is the artifact.

**Re-running, and what it actually yields.** Four producers were re-run with the documented
configuration (`--n-directions 32`, `--n-query 64`, not the current defaults, which differ). Every one
of them reproduced the *conclusion* and none of them reproduced the *digits*:

| Artifact | documented | re-run 2026-09-25 |
|---|---|---|
| `error_law_bound.json` | no violation; looseness `11.5x` (cube) … `31.8x` (slab 1/8); isotropic `98x`–`5479x` | no violation; `12.24x` … `28.96x`; isotropic `103x`–`1249x` |
| `selfcertify_surplus.json` | ratio median `1.008`, range `1.000`–`1.803`; sign median `0.998`; gain median `1.24x`, min `0.68x` | median `1.014`, range `1.000`–`2.775`; sign median `0.9954`; gain median `1.23x`, min `0.73x` |
| `selfcertify_order_operator.json` | ratio median `0.27` / `0.15`, ranges over 8–10 decades; `-cos` median `-0.12` / `-0.25`; bar median `0.71` / `0.34`, worst `3.5e7` | median `0.190`; `-cos` median `-0.109`; bar median `0.295`, worst `166` |
| `selfcertify_operator.json` (angle family) | bar underestimates by `1.57x`–`9.42x`, median `3.43x`; direction alignment `~0.0`; extrapolation gain `0.97x` | bar underestimates by `3.27x`–`22.42x`, median `9.27x`; gain median `1.00x`, range `0.95`–`1.02` |

The qualitative claims are untouched — "no violation", "the surplus is the error in the single cell",
"the surplus does not survive assembly", "neither family is shippable" all still hold, in the same
direction and the same orders of magnitude. But the numbers moved, in one case by five decades in the
worst case, and in the angle family the median understatement moved by a factor of 2.7. Those re-run
outputs are therefore **not** committed under the canonical artifact names;
they live in `outputs/rerun_20260925/` with their logs. Overwriting `outputs/error_law_bound.json` with
a different measurement and calling it provenance is precisely the failure this document exists to
avoid.

**Lesson for the remaining items:** search the logs first. Every missing artifact whose script prints
its JSON can be recovered exactly; only artifacts whose scripts print nothing need a re-run, and a
re-run produces a new measurement that must be labelled as one.


## 4. The gap this section used to record, and how it closed

**CLOSED 2026-09-25.** This section said the E3 sweep's input, `data_cache/synthetic_n200000.npz`,
could be rebuilt but only verified against a truncated hash: PROVENANCE pinned it as
`pos_sha256 84dcab6c…`, eight hex characters of sixty-four.

The cloud was rebuilt with the documented command and the guess was checked rather than assumed:

| | value |
|---|---|
| `pos_sha256` | `84dcab6c14c05d9d905e8e2a729956c5bda662e9566613a6c3ee432f010570ef` |
| `.npz` file sha256 | `490FD97ADB8AA08AE41EC75AA621A1A651943E83848DCDF23D97535A3CBDC0A3` |

The first eight characters are exactly the truncated ones, so the rebuild is **byte-identical** to the
original particle set and the table above it is checkable again. `docs/PROVENANCE.md` now carries both
full hashes.

One thing this changed in my own reasoning: I expected the `.npz` file hash to be unstable, on the
theory that `numpy.savez` embeds wall-clock time in its zip entries. It does not — the entries are
stamped `1980-01-01`, verified by reading the archive and by regenerating across a time boundary, so
the *file* hash is reproducible too and either hash can be pinned. Worth recording because "container
formats have timestamps, so only the content hash is stable" is the kind of plausible-sounding claim
that would have gone into this document unverified.

Consequence: the 90-run E3 sweep is now genuinely re-runnable with a verifiable input. It still produces
*new* measurements (rule 1), and the pre-fix sweep it would replace is superseded anyway — but the
"cannot even be checked" objection is gone.

## 5. Order of work, cheapest first

1. `_hessian_constant.py` → log. Instant, no data, and it validates the whole run-and-record loop.
2. `error_law_bound.py`, `selfcertify_surplus.py`, `selfcertify_order_operator.py`. Minutes each.
3. `exact_nbody.py --legacy-geometry --opening-mode center` → the pre-D8 row that currently has no
   artifact at all.
4. `make_synthetic_npz.py` → then the 90-run E3 sweep → `summarize_e3.py` → the two summary files.
5. `selfcertify_operator.py`, then the equal-mass control.
6. The `e4_seed*` series, which is the only row that needs the 2.3M snapshot and real time.
7. `vjp_n100000_prefix_bug.json` last, because it requires re-introducing a fixed bug on purpose and
   is the only item where the re-run is not a faithful reconstruction of "what the code did" unless
   the pre-fix code is restored verbatim.

Cross-reference: `docs/CHECKS.md` item 27 (the pointer inventory), `docs/PROVENANCE.md` §2 (the index
being repaired).

---

## 6. Pilot results (2026-09-25, before committing to the full re-run)

The two cheapest items were run first, on purpose: if reproduction does not hold on this machine, the
whole "redo the 27" plan is unsound and it is better to learn that before booking hours.

**Recovered — `outputs/hessian_constant.log`.** `scripts/_hessian_constant.py` reproduces the
appendix's claim from scratch: agreement with the closed forms reaches `2.75e-7` at `l=12`, against
the `2.8e-7` the manuscript quotes for `l\le 12` (`appendices.tex:245`, `:389`). No data file, no RNG,
so this is a genuine recovery rather than a lookalike. The log is now tracked at
`outputs/hessian_constant.log` and the PROVENANCE row resolves.

**NOT reproduced — the pre-D8 `tab:exact` row.** `scripts/exact_nbody.py --legacy-geometry
--opening-mode center --n 2000` produces

| | rel. error | cosine |
|---|---|---|
| the manuscript's pre-D8 row | `0.021419` | `0.999771` |
| the re-run today | `0.019064621331466167` | `0.9998182058334351` |
| the older `outputs/exact_nbody.json` on disk | `0.019234766448254722` | `0.9998151063919067` |

Three distinct values, and the re-run is **not** the missing one. So the `--legacy-geometry` flag
reproduces the *geometry* defect but evidently not the rest of the pre-D8 code state, and no
invocation of the current code will regenerate `0.021419`. Under rule 1 above, that row keeps its
*artifact not retained* marking; adopting `0.0190646` as if it were the old number would be inventing
provenance rather than recovering it. (The timings also moved by 5× — `exact_time_s` 0.42 s now
against `0.0795` s in the paper — which is the already-disclosed machine-specificity of that column,
and is a reminder that the timing row can never be "recovered", only re-measured.)

**Consequence for the plan:** items that reproduce are worth running. Items whose old value depends on
a code state that no longer exists cannot be recovered by re-running at all, and the honest end state
for those is a documented gap. The list in §2 should therefore be treated as "candidates for
recovery", not "artifact regenerable on demand".

