"""Print the multipole-order sweep tables side by side, legacy geometry vs fixed."""
import json
import os

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(name):
    with open(os.path.join(repo, "outputs", name), encoding="utf-8") as fh:
        return json.load(fh)


def table(doc, title):
    rows = doc["rows"]
    ns = sorted({r["n"] for r in rows})
    thetas = sorted({r["theta"] for r in rows})
    by = {(r["n"], r["theta"]): r for r in rows}
    print(f"=== {title}")
    print("    ratio*theta = err(p=0)/err(p=1) * theta,   rows=N, cols=theta")
    print("    " + "N".rjust(8) + "".join(f"{t:>10.2f}" for t in thetas))
    for n in ns:
        line = f"    {n:>8}"
        for t in thetas:
            r = by.get((n, t))
            line += f"{r['ratio_times_theta']:>10.4f}" if r else f"{'-':>10}"
        print(line)
    if "ratio_times_theta_mean" in doc:
        print(f"    summary over the fitted range: mean={doc['ratio_times_theta_mean']:.6f}  "
              f"std={doc['ratio_times_theta_std']:.6f}  "
              f"scatter={100*doc['ratio_times_theta_rel_scatter']:.4f}%  "
              f"n_valid={doc.get('n_valid_cells')}  n_broken={doc.get('n_broken_cells')}")
    print()


for name, title in (("multipole_order_sweep_legacy.json",
                     "LEGACY geometry (D8a child offset on a bbox root)"),
                    ("multipole_order_sweep_fixed.json",
                     "FIXED geometry (bbox root + sz/4 octant centres) + com criterion")):
    try:
        table(load(name), title)
    except FileNotFoundError:
        print(f"(missing {name})")
