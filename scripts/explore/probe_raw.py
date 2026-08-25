"""Dump raw VizieR ASU-TSV response to inspect the true column layout."""
import urllib.parse
import urllib.request

params = {
    "-source": "II/246",
    "-out.max": "12",
    "-out": "RAJ2000,DEJ2000,Jmag,Hmag,Kmag,Qflg",
    "-out.all": "",
    "_c": "240.0 -46.0",
    "_r": "5",
}
qs = urllib.parse.urlencode(params, safe="-:+-")
qs = qs.replace("%2D", "-")
url = f"https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?{qs}"
req = urllib.request.Request(url, headers={"User-Agent": "dsh-laniakea/0.1"})
raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
print(raw)
