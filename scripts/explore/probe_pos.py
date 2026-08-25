"""Identify which VizieR positional parameters actually constrain the sky cone."""
import urllib.request

FORMATS = [
    ("c_rm", "-source=II/246&-out.max=10&_c=240.0+-46.0&-c.rm=5"),
    ("c_r_deg", "-source=II/246&-out.max=10&_c=240.0+-46.0&-c.r=5"),
    ("c_r_arcmin", "-source=II/246&-out.max=10&_c=240.0+-46.0&-c.r=300"),
    ("centerhole", "-source=II/246&-out.max=10&-c=240.0+-46.0&-c.rm=5"),
    ("plus", "-source=II/246&-out.max=10&-c=240.0%2B-46.0&-c.rm=5"),
    ("c_rm_paren", "-source=II/246&-out.max=10&-c=240.0+-46.0&-c.rm=5"),
]


def fetch(q):
    url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + q
    req = urllib.request.Request(url, headers={"User-Agent": "dsh/0.1"})
    return urllib.request.urlopen(req, timeout=40).read().decode("utf-8")


def decs(text):
    out = []
    for ln in text.splitlines():
        if not ln.strip() or ln.startswith("#") or ln.startswith("Coosys"):
            continue
        parts = ln.split("\t")
        if len(parts) >= 2:
            try:
                out.append(float(parts[1]))
            except ValueError:
                pass
    return out


for name, q in FORMATS:
    try:
        text = fetch(q)
        d = decs(text)
        near = [x for x in d if -90 < x < 90 and not (89 < abs(x) < 91)]
        print(f"[{name}] dec_samples={d[:6]}  n={len(d)}")
    except Exception as exc:
        print(f"[{name}] ERR {exc}")
