import os
import re
import sys

# The comment-stripping rule has exactly one implementation, in _check_tex.py, so the two checks
# cannot drift apart on it. It is needed here for the same reason: this script's ref/label scan is a
# regex over raw source, and a `\ref` written inside a comment is not a reference. Not hypothetical
# -- a comment in paper.tex that *documents* the PROP:BOUND defect was reported here as a dangling
# reference, i.e. the diagnosis of a bug was itself flagged as a bug.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _check_tex import strip_comments  # noqa: E402


def load_with_inputs(path: str, seen: set[str] | None = None) -> str:
    """Read `path` with every \\input{...} expanded.

    The appendix block lives in a shared `appendices.tex` that both venue versions include, so
    reading only `paper.tex` no longer sees most of the paper's content. Before this fix the script
    crashed on a missing `\\appendix` -- and because it crashed *instead of* printing LOST lines, a
    `grep LOST` over its output looked like a pass. A check whose failure mode reads as success is
    the one defect this project keeps rediscovering, so this script now also exits non-zero.
    """
    seen = seen or set()
    real = os.path.abspath(path)
    if real in seen:
        return ""
    seen.add(real)
    base = os.path.dirname(real)
    # Raw, comments included: the measurement-presence checks below do NOT strip comments, because
    # one of the things they verify ("aastex collaboration fix") is documented *in* a comment. A
    # comment-free view reports it as LOST. Only the ref/label scan further down strips.
    text = open(real, encoding="utf-8").read()

    def repl(m: re.Match) -> str:
        target = m.group(1).strip()
        for cand in (target, target + ".tex"):
            full = os.path.join(base, cand)
            if os.path.exists(full):
                return load_with_inputs(full, seen)
        return ""

    return re.sub(r"\\input\{([^}]+)\}", repl, text)


repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t = load_with_inputs(os.path.join(repo, "paper.tex"))
split = t.index("\\appendix") if "\\appendix" in t else len(t)
body, appx = t[:split], t[split:]

checks = {
    # --- E3 / VJP, post-D8 (the failure narrative was withdrawn with D8) ---
    # The amplification maximum and the gradient-error median are quoted to two significant figures
    # on purpose: a re-run of the identical configuration on a second platform moves the 12-seed
    # median ~30% (1.1e-4 there vs 1.4e-4 here) while the maxima move a few per cent. See the
    # "Precision of the median column" paragraph in the paper.
    "E3 table (tab:vjp)": "label{tab:vjp}",
    "E3 amplification max 0.78": "0.78",
    "E3 zero failures column": "failures \\\\",
    "E3 gradient err 3.3e-4": "3.3\\times10^{-4}",
    "E3 cosine 0.999992": "0.999992",
    "E3 platform-scatter disclosure": "Precision of the median column",
    # --- D8 disclosure ---
    "D8 defect id": "(D8)",
    "D8 offset by a full cell side": "full cell side",
    "D8 97--99% of cells": "$97$--$99",
    "D8 payoff 11--33x": "$11$--$33\\times",
    "D8 legacy flag": "legacy\\_geometry",
    # --- second-derivative bound, at scale ---
    "bound at-scale looseness 426x": "426\\times",
    "bound float64 flag": "--field-dtype float64",
    "bound float32 counterexample 32.6": "32.6\\times",
    "tab:meannotbound present": "label{tab:meannotbound}",
    "mean-vs-worst 0.792": "0.792",
    # --- sampling uncertainty at 16.7M: 11 draws at the PUBLISHED configuration (Q=1024) ---
    # Superseded an earlier 3-draw Q=2048 statement of 0.2% for the p=0 force, which was a 36x
    # under-estimate; see POSTD8_RECONCILIATION 1b.
    "16.7M sampling scatter 7.3": "7.3\\%",
    "heavy-tail explanation median/mean": "median/mean $=0.55$",
    "factor-2.0 insensitivity checked": "neither the maximum nor the minimum of",
    "11-draw supersession disclosed": "supersedes an earlier version that quoted three draws",
    # --- ApJS positioning: the GIZMO motivation, and no ML framing ---
    "GIZMO tidal-timestep citation": "grudic2020tidal",
    "production code force-calibrated opening": "calibrate it against the",
    "Zel'dovich class citation": "zeldovich1970",
    # --- AAS submission form ---
    "aastex631 class": "documentclass[anonymous]{aastex631}",
    "anonymous style option in use": "\\documentclass[anonymous]",
    "aastex collaboration fix": "currCollabLimit0",
    # --- bound verified at the title scale, 16.7M (2026-09-13) ---
    "bound 16.7M looseness 436": "436\\times",
    "bound 16.7M title-scale claim": "verified at the scale in this paper's title",
    "bound 16.7M tightest ratio": "$28.3\\times$",
    # --- D1c: the withdrawn task is circular, not merely leaked ---
    "D1c present": "(D1c)",
    "D1c circularity statement": "Bayes-optimal MSE of this regression",
    "D1c no longer claims N-dependence": "depends on which \\emph{node features}",
    # --- re-measured headline numbers ---
    "exact N-body 0.001996": "0.001996",
    "pre-D8 exact 0.021419": "0.021419",
    "order constant 2.374879": "2.374879",
    "order scatter 4.93": "4.93",
    "pre-D8 constant 1.171830": "1.171830",
    "tidal constant 1.774": "1.774",
    "tidal scatter 2.9": "2.9\\%",
    # --- retained structure ---
    "2.3M sampled table": "label{tab:sampled}",
    "order sweep table": "label{tab:ordersweep}",
    "exact N-body table": "label{tab:exact}",
    "2.3M particles claim": "2.3M",
    "app:surface section": "label{app:surface}",
    "app:diff measured gradient": "Measured gradient error through the operator",
    "app:percell per-theta table": "label{app:percell}",
}
checks["_withdrawn_theta70_narrative"] = "5/15"   # must be absent now
print("=== measurement-presence check ===")
# Match against whitespace-normalised text. A check keyed to a phrase that happens to straddle a line
# wrap reports LOST even though the sentence is present, which turns a rewording into a false alarm --
# observed directly when the sampling paragraph was rewritten. Normalising both sides removes that.
tn = re.sub(r"\s+", " ", t)
missing_checks = []
for k, v in checks.items():
    present = re.sub(r"\s+", " ", v) in tn
    if k.startswith("_withdrawn"):
        ok = not present
        print(("  OK   " if ok else "  STILL PRESENT ") + k + " (should be absent)")
    else:
        print(("  OK   " if present else "  LOST ") + k)
        if not present:
            missing_checks.append(k)

print("\n=== float inventory ===")
print("  main-body numbered tables :", len(re.findall(r"\\begin\{table\}", body)))
print("  main-body center tables   :", len(re.findall(r"\\begin\{center\}", body)))
print("  appendix numbered tables  :", len(re.findall(r"\\begin\{table\}", appx)))
print("  appendix center tables    :", len(re.findall(r"\\begin\{center\}", appx)))
print("  main-body words           :", len(body.split()))
print("  appendix words            :", len(appx.split()))

print("\n=== new/changed labels resolve? ===")
# Comment-stripped here, and only here. Raw source is the wrong input for a ref/label scan (a \ref
# written inside a comment is not a reference, and a \label inside one defines nothing) and the right
# input for the presence checks above; the two needs are different and must not share one view.
refsrc = strip_comments(t)
labels = set(re.findall(r"\\label\{([^}]+)\}", refsrc))
refs = set(re.findall(r"\\ref\{([^}]+)\}", refsrc))
missing = sorted(refs - labels)
print("  refs with no label:", missing if missing else "NONE")

if missing_checks or missing:
    print(f"\nFAILED: {len(missing_checks)} measurement(s) lost, {len(missing)} dangling ref(s)")
    sys.exit(1)
print("\nPASSED: every awaited measurement present, every ref resolves")

