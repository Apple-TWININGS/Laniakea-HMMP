"""Debug VizieR coordinate filtering: identify the correct query format."""
import urllib.request

CANDIDATES = [
    ("center_rm", "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=II/246&-out.max=15&-c=240.0+-46.0&-c.rm=5&_RAJ2000=0"),
    ("center_r", "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=II/246&-out.max=15&-c=240.0+-46.0&-r=5"),
    ("center_eq", "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=II/246&-out.max=15&-c=240.0%20-46.0&_r=5"),
    ("coord_noc", "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?-source=II/246&-out.max=15&RAJ2000=240&-DEJ2000=-46&-Rad=5&-out=RAJ2000,DEJ2000"),
]
for name, url in CANDIDATES:
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "dsh-laniakea/0.1"})
        raw = urllib.request.urlopen(req, timeout=40).read().decode("utf-8")
        # Count non-comment, non-header data lines.
        data_lines = [
            ln for ln in raw.splitlines()
            if ln.strip() and not ln.startswith("#") and not ln.startswith("Coosys")
        ]
        print(f"[{name}] HTTP_OK  data_lines={len(data_lines)}")
        if data_lines:
            print("   first:", data_lines[0][:160])
    except Exception as exc:  # noqa: BLE001
        print(f"[{name}] ERROR {exc}")
