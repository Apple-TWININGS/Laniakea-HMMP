"""Inspect what columns VII/274 (2MASS XSC) actually exposes via ASU."""
import urllib.request

q = (
    "-source=VII/274"
    "&-out.max=5"
    "&-c=240.0+-46.0"
    "&-c.rm=300"
    "&_RAJ2000=240&_DEJ2000=-46"
)
url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + q
req = urllib.request.Request(url, headers={"User-Agent": "dsh-laniakea/0.1"})
raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
print(raw[:4000])
