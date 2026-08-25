"""Fetch REAL galaxy positions + heliocentric velocities (redshift) + luminosities
around the Laniakea / Great Attractor region, and plot the sky distribution.

Sources: Tully 2015 2MASS galaxy group catalog (VizieR J/AJ/149/171). This is the
same "Cosmicflows / Laniakea" storyline, so it directly supports the manuscript's
galaxy-flow claim. We use ICRS RA/Dec and the heliocentric velocity as the
distance/redshift proxy.

Outputs (into outputs/laniakea/):
    laniakea_galaxies.csv     -- ra_deg, dec_deg, vel_km_s, kmag, group, nmembers
    laniakea_galaxies.png     -- sky map, colour = recessional velocity
"""
import csv
import os
import urllib.request

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = "outputs/laniakea"
os.makedirs(OUT, exist_ok=True)

FIELD = "J/AJ/149/171"          # Tully 2015, 2MASS galaxy groups (with velocities)
CENTERS = [
    ("great_attractor", 240.0, -46.0, 500.0, 6000),
    ("laniakea_north", 206.0, 6.0, 500.0, 6000),
]


def query(source, ra, dec, rad_arcmin, n):
    q = f"-source={source}&-out.max={n}&-c={ra}+{dec}&-c.rm={rad_arcmin}"
    url = "https://vizier.cfa.harvard.edu/viz-bin/asu-tsv?" + q
    req = urllib.request.Request(url, headers={"User-Agent": "dsh-laniakea/0.1"})
    return urllib.request.urlopen(req, timeout=90).read().decode("utf-8")


def parse(text):
    """Return list of dicts with ra_deg, dec_deg, vel_km_s, kmag, group, nmembers.

    Works on the Tully 2015 table5 sub-table whose header is the 20-column row:
      PGC LEDA GLON GLAT MType HV Kmag logLKi f_Nest Nest Nmb PGC1 Dist
      GSGLON GSGLAT logLK Mlum Simbad _RA.icrs _DE.icrs
    """
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.startswith("#") and not ln.startswith("Coosys")]
    # Locate the header row of the table5 sub-table: it contains both _DE.icrs and
    # HV (heliocentric velocity = redshift). Several sub-tables carry _DE.icrs, so
    # HV is the disambiguator.
    headers = None
    hdr_idx = None
    for i, ln in enumerate(lines):
        parts = ln.split("\t")
        if "_DE.icrs" in parts and "HV" in parts:
            headers = parts
            hdr_idx = i
            break
    if hdr_idx is None:
        return []

    def col_index(name):
        for j, h in enumerate(headers):
            if h.strip() == name:
                return j
        return None

    c_ra = col_index("_RA.icrs")
    c_dec = col_index("_DE.icrs")
    c_hv = col_index("HV")
    c_k = col_index("Kmag")
    c_nest = col_index("Nest")
    c_nmb = col_index("Nmb")

    rows = []
    for ln in lines[hdr_idx + 1:]:
        parts = ln.split("\t")
        if c_ra is None or c_ra >= len(parts):
            continue
        try:
            ra = float(parts[c_ra])
            dec = float(parts[c_dec]) if c_dec is not None and c_dec < len(parts) else float("nan")
        except ValueError:
            continue
        if not (0 <= ra <= 360 and -90 <= dec <= 90):
            continue
        vel = float(parts[c_hv]) if c_hv is not None and c_hv < len(parts) and parts[c_hv] else float("nan")
        kmag = float(parts[c_k]) if c_k is not None and c_k < len(parts) and parts[c_k] else float("nan")
        group = int(parts[c_nest]) if c_nest is not None and c_nest < len(parts) and parts[c_nest] else -1
        nmemb = int(parts[c_nmb]) if c_nmb is not None and c_nmb < len(parts) and parts[c_nmb] else 1
        rows.append({"ra": ra, "dec": dec, "vel": vel, "kmag": kmag, "group": group, "n": nmemb})
    return rows


def main():
    combined = {}
    for label, ra, dec, rad, n in CENTERS:
        try:
            rows = parse(query(FIELD, ra, dec, rad, n))
            ok = [r for r in rows if abs(r["dec"]) < 88 and r["ra"] > 1]
            print(f"[ok] {label} ({ra},{dec}): {len(rows)} rows, {len(ok)} galaxies")
            for r in ok:
                combined[(round(r["ra"], 2), round(r["dec"], 2))] = r
        except Exception as exc:
            print(f"[err] {label}: {exc}")

    uniq = list(combined.values())
    if not uniq:
        print("No rows.")
        return

    csv_path = os.path.join(OUT, "laniakea_galaxies.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["ra_deg", "dec_deg", "vel_km_s", "kmag", "group", "nmembers"])
        w.writeheader()
        for r in uniq:
            w.writerow({
                "ra_deg": r["ra"], "dec_deg": r["dec"],
                "vel_km_s": "" if np.isnan(r["vel"]) else round(r["vel"], 1),
                "kmag": "" if np.isnan(r["kmag"]) else round(r["kmag"], 2),
                "group": r["group"], "nmembers": r["n"],
            })
    print(f"[write] {csv_path} ({len(uniq)} galaxies)")

    with_vel = [r for r in uniq if not np.isnan(r["vel"])]
    if with_vel:
        vel = np.array([r["vel"] for r in with_vel])
        print("vel km/s: min", vel.min(), "max", vel.max(), "median", np.median(vel))

    # Sky map, colour = recessional velocity (a real redshift proxy).
    fig, ax = plt.subplots(figsize=(8.5, 5))
    if with_vel:
        sc = ax.scatter([r["ra"] for r in with_vel], [r["dec"] for r in with_vel],
                        c=[r["vel"] for r in with_vel], s=8, cmap="plasma", alpha=0.85, edgecolors="none")
        cbar = fig.colorbar(sc, ax=ax)
        cbar.set_label("Heliocentric velocity (km/s)")
    else:
        ax.scatter([r["ra"] for r in uniq], [r["dec"] for r in uniq], s=8, alpha=0.6, c="tab:red")
    ax.set_xlabel("Right Ascension (deg)"); ax.set_ylabel("Declination (deg)")
    ax.set_title(f"Laniakea / Great Attractor galaxies (Tully 2015, {len(uniq)})")
    ax.grid(alpha=0.3)
    png = os.path.join(OUT, "laniakea_galaxies.png")
    fig.savefig(png, bbox_inches="tight", dpi=120); plt.close(fig)
    print(f"[write] {png}")
    print("RA:", round(min(r["ra"] for r in uniq), 1), "-", round(max(r["ra"] for r in uniq), 1))
    print("Dec:", round(min(r["dec"] for r in uniq), 1), "-", round(max(r["dec"] for r in uniq), 1))
    print("galaxies with velocity:", len(with_vel))


if __name__ == "__main__":
    main()
