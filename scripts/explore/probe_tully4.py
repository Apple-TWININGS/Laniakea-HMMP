"""Dump the exact 20-col table5 data block to see Nest/Nmb and _RA.icrs values."""
import urllib.request

q = "-source=J/AJ/149/171&-out.max=6&-c=240.0+-46.0&-c.rm=500"
url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + q
req = urllib.request.Request(url, headers={"User-Agent": "dsh-laniakea/0.1"})
raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
lines = [ln for ln in raw.splitlines() if ln.strip() and not ln.startswith("#") and not ln.startswith("Coosys")]
# find header row with _DE.icrs, print following 6 lines with column tags
for i, ln in enumerate(lines):
    parts = ln.split("\t")
    if "_DE.icrs" in parts:
        print("HEADER:", parts)
        for k in range(i + 1, min(i + 7, len(lines))):
            dp = lines[k].split("\t")
            print(f"  DATA[{k-i-1}] len={len(dp)}:", dp)
        break
