"""Catalogue feasibility scan around the Great Attractor (240,-46)."""
import urllib.request

# Candidate galaxy catalogues (id, has_redshift_col)
CATS = [
    ("II/246", False),   # 2MASS PSC (point sources; dense but stars+galaxies)
    ("VII/233", False),  # 2MASS XSC (extended -> galaxies)
    ("V/154", True),     # SDSS DR16 (galaxies + redshift)
    ("J/A+A/509/A63", True),  # 2MRS-ish
    ("V/159", True),     # SDSS (photometry + spec redshift)
    ("I/317", True),     # SDSS DR12
]


def query(source, n=30, ra=240.0, dec=-46.0, rad=300.0):
    q = f"-source={source}&-out.max={n}&-c={ra}+{dec}&-c.rm={rad}"
    url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + q
    req = urllib.request.Request(url, headers={"User-Agent": "dsh-laniakea/0.1"})
    return urllib.request.urlopen(req, timeout=60).read().decode("utf-8")


def data_lines(text):
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#") and not ln.startswith("Coosys")]
    # count rows after the RAJ2000 header line
    for i, ln in enumerate(lines):
        if ln.split("\t")[0].startswith("RAJ2000") or ln.split("\t")[0].startswith("_RAJ2000"):
            return i, len(lines) - i - 1
    return -1, len(lines)


for src, has_z in CATS:
    try:
        text = query(src)
        idx, nrows = data_lines(text)
        title = ""
        for ln in text.splitlines():
            if ln.startswith("#Title:"):
                title = ln.split(":", 1)[1].strip()
                break
        print(f"[{src}] rows={nrows:3d}  z={has_z}  :: {title[:60]}")
        if idx >= 0:
            # print the header row so we can read column names
            hdr = [ln for ln in text.splitlines() if ln.startswith("RAJ2000") or ln.startswith("_RAJ2000")]
            if hdr:
                print("      cols:", hdr[0].split("\t")[:8])
    except Exception as exc:
        print(f"[{src}] ERR {exc}")
