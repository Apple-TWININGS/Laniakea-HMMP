"""Extract Laniakea supercluster centre coordinates from Wikipedia wikitext."""
import json
import re
import urllib.request

url = "https://en.wikipedia.org/w/api.php?action=parse&page=Laniakea_Supercluster&prop=wikitext&format=json"
req = urllib.request.Request(url, headers={"User-Agent": "dsh-laniakea/0.1"})
data = json.loads(urllib.request.urlopen(req, timeout=40).read().decode("utf-8"))
wt = data["parse"]["wikitext"]["*"]
print("wikitext len", len(wt))

# Look for coordinate template or stated centre.
for kw in ["ra", "dec", "right ascension", "declination", "RA", "Dec", "centre", "center", "1918"]:
    hits = list(re.finditer(kw, wt, flags=re.IGNORECASE))
    if hits:
        m = hits[0]
        s = max(0, m.start() - 120)
        print(f"--- {kw!r} @ {m.start()} ---")
        print(wt[s : m.start() + 160].replace("\n", " "))
