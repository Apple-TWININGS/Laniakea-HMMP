"""Markdown table integrity + key-number sync against the paper (editing helper, not part of the paper).

Two jobs, and the second one is why this file was rewritten.

**Table integrity.** Every markdown table must have a consistent column count. That part always
worked.

**Key-number sync.** Every high-precision number a companion document quotes should also appear in
the paper, because the paper is the single source of truth for measured values and the companion
documents drift silently when it is rescoped. For a long time the docstring above claimed this check
existed while the body only counted table columns -- the same "a check that cannot fail" failure the
project keeps rediscovering, and it cost real time: a covering letter was found addressed to the
wrong venue with five superseded numbers in it, and nothing in the repository could have noticed.

Numbers that legitimately appear only in a companion document go in `ALLOWED` with a reason, and
every accepted entry is printed with its reason. A whitelist that prints nothing is a silent
suppression, which is the failure mode this file exists to avoid.

Usage:
    python scripts/_check_md.py [--paper paper.tex] README.md covering_letter.md ...

Running it with no documents is an error, not a pass. It used to `for path in sys.argv[1:]` over an
empty list and print nothing, exit zero -- so a bare invocation read as "clean" when it had checked
nothing at all.
"""
from __future__ import annotations

import io
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check_tex import load_with_inputs  # noqa: E402  (comment-stripping rule lives in one place)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# A number counts as "high precision" if it carries three or more decimals: measured quantities in
# this paper are quoted to four or more, while version strings, section numbers and dates are not.
NUM_RE = re.compile(r"\d+\.\d{3,}")

# (document, number) -> why it is allowed to be absent from the paper. Both halves are required:
# keying on the document means a number allowed in README is not thereby allowed in a covering letter
# that goes to an editor.
#
# Each reason is verified against the paper, not asserted. Two entries were **removed** on 2026-09-15
# because their reasons were false and they were masking stale values:
#   * "0.999815" -- claimed as "the paper does not print the cosine". The paper prints it
#     (paper.tex:376) as 0.999998; 0.999815 was the PRE-D8 cosine, sitting in the same table as the
#     post-D8 force error and contradicting the README's own Status table.
#   * "0.047402" / "0.141805" -- claimed as "a cost datum the paper's cost tables do not carry". The
#     paper does carry the comparison, at N=2000 with different values (0.0758 / 0.0795 s,
#     paper.tex:381-382), and reads it as "no advantage yet" rather than as a measured ratio.
# That is the failure this file exists to prevent: an exemption with an unverified reason is a
# suppression mechanism, and it will hide exactly the drift the check was built to catch.
ALLOWED: dict[str, dict[str, str]] = {
    "README.md": {
        "0.221": "sparse-versus-dense far-field timing; the README labels this table "
                 "'old -- not a correctness reference' in the text immediately above it, and no "
                 "artifact for it is committed under docs/provenance/",
        "10.820": "same legacy timing table",
        "0.7260": "sparse-versus-dense mean relative difference; the README states in the same "
                  "paragraph that the dense column is 'a legacy comparator kept only to size the "
                  "memory/time argument' (the two fields are not expected to agree)",
        "0.563": "a/r <= 0.563, the maximum over the geometry audit of the SINGLE published 2.3M "
                 "com run that the README's 'at scale' row describes; the paper quotes the "
                 "six-run maximum instead (a/r <= 0.750, appendices.tex:484) and does not print this "
                 "single-draw ratio",
        # --- added 2026-09-21, each verified against the README paragraph that carries it -----
        # Two groups. (1) Before/after pairs: the README keeps the pre-D8 values beside the
        # post-D8 ones on purpose -- the pair IS the evidence for defect D8 -- and the paper
        # quotes only the current member. (2) README-only working numbers that no manuscript
        # sentence claims.
        "0.0014014": "pre-D8 opening-angle sweep, kept in the README as the superseded member of "
                     "a before/after pair; the paper quotes the post-D8 set "
                     "(0.0032450 ... 0.00018170) and never the pre-D8 one",
        "0.0020573": "same pre-D8 opening-angle sweep",
        "0.0032196": "same pre-D8 opening-angle sweep",
        "0.0055946": "same pre-D8 opening-angle sweep",
        "0.0116907": "same pre-D8 opening-angle sweep",
        "20.245353": "pre-D8 forward-pass growth, kept as the superseded member of the cost "
                     "before/after pair; the paper quotes 47.79x (A800) instead",
        "0.015864": "fixed-density scaling ladder, N=1e3 rung: a README table of four measured "
                    "times; the paper quotes only the growth ratios (1000.85x vs 974.38x)",
        "0.212561": "fixed-density scaling ladder, N=8e3 rung",
        "2.160929": "fixed-density scaling ladder, N=64e3 rung",
        "15.877789": "fixed-density scaling ladder, N=512e3 rung",
        "6.946166": "post-D8 forward-pass time at N=20000 on CPU, the endpoint of the device "
                    "comparison; the paper quotes the ratio (26.68x) rather than the time",
        "28.673533": "the O(N log N) reference ratio the scaling script prints for N=1e3->2e4 -- a "
                     "printed constant, not a measurement of this operator",
        "0.164": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.044": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.049": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.27": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.9": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.337": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.181": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.131": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.54": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "1.4": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "1.013": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.629": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.258": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.62": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "2.4": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "1.470": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "1.206": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.374": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.82": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "3.2": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "1.872": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "2.024": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.482": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "1.08": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "4.2": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "3.663": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "6.027": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.778": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "1.65": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "7.7": "measured wall-clock from the crossover ladder (scripts/measure_crossover.py, outputs/crossover_cpu_run2.json); the README keeps the per-point times because that is the raw data behind the bracket, while paper.tex quotes only the bracket, the interpolated crossover and the ratios, since an absolute timing column is machine-specific",
        "0.001": "the fixed-density ladder's family parameter (particles per unit volume), i.e. "
                 "the definition that makes the family self-similar, not a measured quantity",
        # --- added for the restructure + integrity audit; each verified against the artifact ---
        "0.0277": "the sibling repository's pre-D8 500K reconstruction number, quoted only in the "
                  "cross-repository hazard note so its owner can fix "
                  "lumyn_v14/lumyn/docs/RESEARCH_DIRECTION.md:48; not this paper's number, and it "
                  "appears in docs/PROVENANCE.md, not in paper.tex",
        "0.0320": "the companion value of the same withdrawn sibling comparison",
        "0.7747107442010578": "the p=0 VJP amplification maximum of the SUPERSEDED 12-seed run, from "
                             "docs/provenance/artifacts/e3_sweep_fixed_summary_p0.json; the README "
                             "quotes it only to explain the historical 0.78-vs-0.77 rounding error",
        "0.757516": "the p=0 VJP amplification maximum of the current 15-seed run, from "
                    "docs/provenance/artifacts/e3_sweep_postd8_15seed_summary_p0.json; paper.tex prints "
                    "it as 0.76, and the README states the unrounded value so the rounding is checkable",
        "1.0175": "the p=1 VJP amplification maximum (1.0175398134131326 rounded) -- the one committed "
                  "configuration above one, i.e. why the contraction claim is scoped to p=0; the paper "
                  "does not print it",
        "1.0175398134131326": "the same p=1 maximum unrounded, from "
                             "docs/provenance/artifacts/e3_sweep_fixed_summary_p1.json",
        "0.019235": "far_field_rel_error in outputs/exact_nbody.json (0.019234766448254722 rounded), "
                    "quoted only to explain why the script->result map was repointed away from that "
                    "file; a pre-D8 far-field-only run, not tab:exact",
        "0.999815": "far_field_cosine in the same pre-D8 file, quoted for the same reason",
    },
}


def sync(paper_path: str, docs: list[str]) -> int:
    truth = set(NUM_RE.findall(load_with_inputs(paper_path)))
    print(f"paper: {os.path.relpath(paper_path, REPO)}   distinct high-precision numbers: {len(truth)}")

    failed = 0
    for doc in docs:
        t = io.open(doc, encoding="utf-8").read()
        quoted = sorted(set(NUM_RE.findall(t)))
        absent = [x for x in quoted if x not in truth]
        allowed = ALLOWED.get(os.path.basename(doc).replace(os.sep, "/"), {})
        violations = [x for x in absent if x not in allowed]
        accepted = [x for x in absent if x in allowed]

        blocks = re.findall(r"(?m)((?:^\|.*\|\s*$\n?)+)", t)
        broken = 0
        for i, b in enumerate(blocks, 1):
            rows = [r for r in b.strip().split("\n") if r.strip()]
            # Count only UNESCAPED pipes, and ignore pipes inside inline-code spans. A naive
            # r.count("|") reports a false mismatch on a header such as `per-node \|err\|/\|S\|`,
            # which is valid markdown (GitHub renders a literal pipe) and is exactly how the
            # manuscript labels that column. README table 8 hit this false positive on 2026-09-15.
            cols = [len(re.findall(r"(?<!\\)\|", re.sub(r"`[^`\n]*`", "`x`", r)))
                    for r in rows]
            if len(set(cols)) > 1:
                broken += 1
                print(f"  {doc} table {i}: inconsistent columns {cols}")

        status = "OK" if not violations and not broken else "FAIL"
        print(f"  [{status}] {doc}: {len(blocks)} tables, {broken} broken | quotes {len(quoted)} "
              f"high-precision numbers, {len(absent)} not in the paper "
              f"({len(accepted)} allowed by reason, {len(violations)} unexplained)")
        if accepted:
            print("      allowed absences (each needs a reason, so none can hide):")
            for num in accepted:
                print(f"        {num}  -- {allowed[num]}")
        if violations:
            print("      UNEXPLAINED -- either a stale number or add it to ALLOWED with a reason:")
            for num in violations:
                print(f"        {num}")
        failed += len(violations) + broken
    return failed


def main() -> int:
    args = sys.argv[1:]
    paper_path = os.path.join(REPO, "paper.tex")
    if "--paper" in args:
        i = args.index("--paper")
        paper_path = args[i + 1]
        del args[i:i + 2]

    if not args:
        print("ERROR: no markdown documents given, so nothing was checked.")
        print("       usage: python scripts/_check_md.py [--paper paper.tex] README.md ...")
        print("       A bare invocation used to exit zero -- that is the bug this refuses to repeat.")
        return 2

    missing = [d for d in args if not os.path.exists(d)]
    if missing:
        print("ERROR: no such file(s):", ", ".join(missing))
        return 2

    failed = sync(paper_path, args)
    print("\nPASSED: every quoted number is in the paper or allowed with a reason"
          if not failed else f"\nFAILED: {failed} problem(s)")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
