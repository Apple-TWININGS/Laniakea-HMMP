"""Parse Tully 2015 with robust column indexing (handle empty/odd leading columns)."""
import urllib.request

q = "-source=J/AJ/149/171&-out.max=8&-c=240.0+-46.0&-c.rm=500"
url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + q
req = urllib.request.Request(url, headers={"User-Agent": "dsh-laniakea/0.1"})
raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")

lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.startswith("Coosys")]
# print non-comment lines with their index and a marked column count
for i, ln in enumerate(lines):
    if ln.startswith("#"):
        continue
    parts = ln.split("\t")
    print(f"{i:2d} ncols={len(parts):2d} : {parts[:14]}")
