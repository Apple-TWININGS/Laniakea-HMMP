import json
import os
import sys

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p0 = json.load(open(os.path.join(repo, "outputs", "e3_sweep_summary_p0.json"), encoding="utf-8"))
p1 = json.load(open(os.path.join(repo, "outputs", "e3_sweep_summary_p1.json"), encoding="utf-8"))

g = {(x["opening_mode"], x["theta"]): x for x in p0["groups"]}
g1 = {(x["opening_mode"], x["theta"]): x for x in p1["groups"]}


def ratio(label, a, b, key, sub):
    av, bv = a[key][sub], b[key][sub]
    print("%-26s com=%-13.4e cell=%-13.4e com/cell=%.3e" % (label, av, bv, av / bv))


for theta in (0.5, 0.6, 0.7):
    c, s = g[("center", theta)], g[("surface", theta)]
    print("theta=%.2f" % theta)
    ratio("  grad_err median", c, s, "grad_rel_err", "median")
    ratio("  grad_err max", c, s, "grad_rel_err", "max")
    ratio("  node_err median", c, s, "node_tidal_rel_err_weighted", "median")
    ratio("  node_err max", c, s, "node_tidal_rel_err_weighted", "max")
    print()

c5, c7 = g[("center", 0.5)], g[("center", 0.7)]
s5, s7 = g[("surface", 0.5)], g[("surface", 0.7)]
print("com  grad median 0.5 -> 0.7 degradation: %.1fx" % (c7["grad_rel_err"]["median"] / c5["grad_rel_err"]["median"]))
print("cell grad median 0.5 -> 0.7 degradation: %.1fx" % (s7["grad_rel_err"]["median"] / s5["grad_rel_err"]["median"]))

amps = []
for doc in (p0, p1):
    for x in doc["groups"]:
        m = x["amplification"]["max"]
        if m == m and m != float("inf"):
            amps.append((m, x["opening_mode"], x["theta"]))
amps.sort()
print("\nfinite amplification maxima, top 5:")
for a in amps[-5:]:
    print("   %.3f  %s theta=%s" % a)

print("\nblow-ups: p0 com=%.0f%% cell=%.0f%% | p1 com=%.0f%% cell=%.0f%%" % (
    100 * g[("center", 0.7)]["frac_blowup"], 100 * g[("surface", 0.7)]["frac_blowup"],
    100 * g1[("center", 0.7)]["frac_blowup"], 100 * g1[("surface", 0.7)]["frac_blowup"]))
print("p1 com node_err max = %.3e ; p1 cell node_err max = %.3e" % (
    g1[("center", 0.7)]["node_tidal_rel_err_weighted"]["max"],
    g1[("surface", 0.7)]["node_tidal_rel_err_weighted"]["max"]))
print("p0 com node_err max = %.3e ; p0 cell node_err max = %.3e" % (
    g[("center", 0.7)]["node_tidal_rel_err_weighted"]["max"],
    g[("surface", 0.7)]["node_tidal_rel_err_weighted"]["max"]))
