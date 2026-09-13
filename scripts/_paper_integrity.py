import os
import re

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
t = open(os.path.join(repo, "paper.tex"), encoding="utf-8").read()
split = t.index("\\appendix")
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
    # --- sampling uncertainty at 16.7M is larger and selective (sec:scale + tab:sampled caption) ---
    "16.7M sampling scatter 7.7": "7.7\\%",
    "heavy-tail explanation median/mean": "median/mean $=0.55$",
    "factor-2.0 insensitivity checked": "neither the maximum nor the minimum of",
    # --- ApJS positioning: the GIZMO motivation, and no ML framing ---
    "GIZMO tidal-timestep citation": "grudic2020tidal",
    "production code force-calibrated opening": "calibrate it against the",
    "Zel'dovich class citation": "zeldovich1970",
    # --- AAS submission form ---
    "aastex631 class": "documentclass{aastex631}",
    "aastex collaboration fix": "currCollabLimit0",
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
for k, v in checks.items():
    present = v in t
    if k.startswith("_withdrawn"):
        ok = not present
        print(("  OK   " if ok else "  STILL PRESENT ") + k + " (should be absent)")
    else:
        print(("  OK   " if present else "  LOST ") + k)

print("\n=== float inventory ===")
print("  main-body numbered tables :", len(re.findall(r"\\begin\{table\}", body)))
print("  main-body center tables   :", len(re.findall(r"\\begin\{center\}", body)))
print("  appendix numbered tables  :", len(re.findall(r"\\begin\{table\}", appx)))
print("  appendix center tables    :", len(re.findall(r"\\begin\{center\}", appx)))
print("  main-body words           :", len(body.split()))
print("  appendix words            :", len(appx.split()))

print("\n=== new/changed labels resolve? ===")
labels = set(re.findall(r"\\label\{([^}]+)\}", t))
refs = set(re.findall(r"\\ref\{([^}]+)\}", t))
missing = sorted(refs - labels)
print("  refs with no label:", missing if missing else "NONE")
