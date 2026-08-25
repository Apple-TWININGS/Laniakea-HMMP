"""Print FULL header of the 20-column table5 sub-table of Tully 2015."""
import urllib.request

q = "-source=J/AJ/149/171&-out.max=3&-c=240.0+-46.0&-c.rm=500"
url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + q
req = urllib.request.Request(url, headers={"User-Agent": "dsh-laniakea/0.1"})
raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")

lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.startswith("Coosys")]
for i, ln in enumerate(lines):
    if ln.startswith("#"):
        continue
    parts = ln.split("\t")
    if len(parts) >= 18:
        # this is a data/header block near the 20-col table
        both = " | ".join(p.strip() for p in parts)
        if parts[0].strip() in ("PGC",) or "HV" in parts:
            print(f"{i:3d} n={len(parts):2d}: {both}")
