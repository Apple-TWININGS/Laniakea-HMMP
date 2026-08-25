"""Find a South-sky galaxy catalogue with redshift at the Great Attractor (240,-46).

SDSS is Survey-North only, so it returns 0 at the Great Attractor. Candidates that
cover the South and carry redshifts: 6dFGS, 2MRS, and HyperLEDA-based catalogues.
"""
import urllib.request

CATS = [
    ("VII/261", "6dF Galaxy Survey (Jones+ 2009)"),
    ("VII/258", "2MASS Redshift Survey (2MRS)"),
    ("J/A+A/482/363", "6dFGS DR3 (Jones+ 2008)"),
    ("J/A+A/636/A84", "2MASS XSC galaxies"),
    ("J/AJ/149/171", "Cosmicflows-3 peculiar velocities"),
]


def query(source, n=20, ra=240.0, dec=-46.0, rad=300.0):
    q = f"-source={source}&-out.max={n}&-c={ra}+{dec}&-c.rm={rad}"
    url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + q
    req = urllib.request.Request(url, headers={"User-Agent": "dsh-laniakea/0.1"})
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8")


def info(text):
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#") and not ln.startswith("Coosys")]
    for i, ln in enumerate(lines):
        head = ln.split("\t")[0]
        if head.startswith("RAJ2000") or head.startswith("_RAJ2000"):
            return i, len(lines) - i - 1, ln.split("\t")[:10]
    title = next((ln.split(":", 1)[1].strip() for ln in text.splitlines() if ln.startswith("#Title:")), "")
    return -1, len(lines), title


for src, desc in CATS:
    try:
        t = query(src)
        idx, nrows, cols = info(t)
        title = next((ln.split(":", 1)[1].strip() for ln in t.splitlines() if ln.startswith("#Title:")), "")
        has_z = any(c.startswith("z") or "redshift" in c or "cz" in c for c in (cols if isinstance(cols, list) else []))
        print(f"[{src}] rows={nrows:3d}  :: {title[:55]}")
        if isinstance(cols, list) and idx >= 0:
            print("      cols:", cols)
    except Exception as exc:
        print(f"[{src}] ERR {exc}")
