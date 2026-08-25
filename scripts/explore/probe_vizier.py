"""Probe VizieR CDS for real galaxy rows near the Laniakea region (raw TSV)."""
import urllib.request

url = (
    "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv"
    "?-source=VII/274"
    "&-out.max=25"
    "&-out=RAJ2000,DEJ2000"
    "&-out.add=_Vr"
    "RAJ2000=265&-DEJ2000=-5&-Rad=3"
)
req = urllib.request.Request(url, headers={"User-Agent": "dsh-laniakea/0.1"})
data = urllib.request.urlopen(req, timeout=40).read().decode("utf-8")
print("LEN", len(data))
print(data[:3000])
