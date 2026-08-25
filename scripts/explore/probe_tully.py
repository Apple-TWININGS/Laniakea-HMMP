"""Inspect J/AJ/149/171 (Tully 2015) columns and confirm redshift at Great Attractor."""
import urllib.request

q = "-source=J/AJ/149/171&-out.max=15&-c=240.0+-46.0&-c.rm=300"
url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + q
req = urllib.request.Request(url, headers={"User-Agent": "dsh-laniakea/0.1"})
raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
print(raw)
