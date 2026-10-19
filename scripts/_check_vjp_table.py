"""Cross-check the manuscript's tab:vjp against the committed summary artifact.

The paper prints the gradient error and the amplification to two significant figures and the
cosine to six decimals; this script applies exactly those roundings to the artifact's
unrounded values, so a "is it 0.78 or 0.77" question is answered by the artifact rather than
by hand.

Comparison is numeric, not textual, on purpose: the paper writes ``1.4e-3`` where the
artifact-valued rounding is ``0.0014``, and the first version of this script compared the two
as strings and reported four false mismatches out of four.

Also documents the one naming mismatch a reader hits: the manuscript's ``geo``
(geometric-centre) row is the artifact's ``center`` opening mode. Same run, different label --
which is why the mapping is written down here and in docs/PROVENANCE.md.

Usage:  python scripts/_check_vjp_table.py
"""
import json

ART = "docs/provenance/artifacts/e3_sweep_postd8_15seed_summary_p0.json"

# The four cells of the manuscript's table exactly as printed, against the artifact's
# (opening_mode, theta) key. Re-pointed 2026-09-25 at the 15-seed re-run, which is now the
# manuscript's source; the previous 12-seed summary is kept under
# docs/provenance/artifacts/e3_sweep_fixed_summary_p0.json and is what the earlier "0.78 vs 0.77"
# question was about. The manuscript's "geo" (geometric-centre) row is the artifact's "center".
EXPECTED = [
    # label, mode, theta, grad med, grad max, cos min, amp med, amp max
    ("com", "com",    0.5, "1.4e-4", "1.4e-3", 0.999999, "0.25", "0.76"),
    ("com", "com",    0.7, "3.1e-4", "5.2e-3", 0.999992, "0.20", "0.67"),
    ("geo", "center", 0.5, "1.6e-4", "1.2e-3", 1.000000, "0.22", "0.65"),
    ("geo", "center", 0.7, "3.5e-4", "5.4e-3", 0.999993, "0.21", "0.67"),
]


def two_sf(x):
    """Value rounded to two significant figures, as a float."""
    return float("%.1e" % x)


def main():
    d = json.load(open(ART, encoding="utf-8"))
    groups = {(g["opening_mode"], g["theta"]): g for g in d["groups"]}
    print("artifact: %s   order=%s weighting=%s files=%s"
          % (ART, d["order"], d["weighting"], d["n_files"]))
    bad = []
    for label, mode, th, gmed, gmax, cmin, amed, amax in EXPECTED:
        g = groups[(mode, th)]
        a, ge, c = g["amplification"], g["grad_rel_err"], g["grad_cosine"]["min"]
        pairs = [
            ("grad med", two_sf(ge["median"]), float(gmed)),
            ("grad max", two_sf(ge["max"]), float(gmax)),
            ("cos min", float("%.6f" % c), cmin),
            ("amp med", two_sf(a["median"]), float(amed)),
            ("amp max", two_sf(a["max"]), float(amax)),
        ]
        diff = [(n, art, pap) for n, art, pap in pairs if abs(art - pap) > 1e-12]
        print("\n[%s] mode=%s theta=%s  n_runs=%d blowups=%d amp>1=%d  %s"
              % (label, mode, th, g["n_runs"], g["n_blowup"], a["n_above_1"],
                 "MATCH" if not diff else "MISMATCH"))
        for n, art, pap in pairs:
            print("   %-9s artifact %-10.6g paper %-10.6g %s"
                  % (n, art, pap, "" if abs(art - pap) <= 1e-12 else "<-- differs"))
        if diff:
            print("   amp max unrounded: %.16f  (two s.f. = %.2f)"
                  % (a["max"], two_sf(a["max"])))
            bad.append((label, th, diff))
    print("\n%d of %d cells disagree with the artifact." % (len(bad), len(EXPECTED)))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
