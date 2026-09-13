"""Per-theta means of ratio*theta over N, for the fixed-geometry force and tidal sweeps."""
import json
import os
import statistics as st

repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def per_theta(path, key):
    with open(os.path.join(repo, "outputs", path), encoding="utf-8") as fh:
        doc = json.load(fh)
    rows = doc["rows"]
    thetas = sorted({r["theta"] for r in rows})
    out = {}
    for t in thetas:
        vals = [r[key] for r in rows if abs(r["theta"] - t) < 1e-9 and key in r]
        if vals:
            out[t] = st.fmean(vals)
    return out


force = per_theta("multipole_order_sweep_fixed.json", "ratio_times_theta")
tidal = per_theta("multipole_order_sweep_tidal_fixed.json", "ratio_rel_times_theta")

print("theta      force      tidal")
for t in sorted(set(force) | set(tidal)):
    print(f"{t:>6.2f}  {force.get(t, float('nan')):>9.4f}  {tidal.get(t, float('nan')):>9.4f}")

for name, d in (("force", force), ("tidal", tidal)):
    sel = [v for t, v in d.items() if t <= 0.5 + 1e-9]
    if sel:
        m, s = st.fmean(sel), st.pstdev(sel)
        print(f"{name}: over theta<=0.5  n={len(sel)}  mean={m:.6f}  std={s:.6f}  scatter={100*s/m:.3f}%")
