"""Parallel chunked download of the CAMELS snapshot using urllib + threads.

Use HTTP Range requests to fetch 8 chunks concurrently, then concatenate them in
order into the final HDF5 file. Verifies the total byte count matches the expected
Content-Length.
"""
import os
import sys
import threading
import urllib.request
import urllib.error

# Default is the L25n256 (25 Mpc/h) IllustrisTNG snapshot. Use --url/--box to pull a
# different box (e.g. L50n256 / L100n256) for cross-scale generalisation.
URL = os.environ.get("CAMELS_URL",
    "https://users.flatironinstitute.org/~camels/Sims/IllustrisTNG/L25n256/CV/CV_14/snapshot_014.hdf5")
TOTAL = int(os.environ.get("CAMELS_TOTAL", 1787841739))
CHUNKS = 8
OUT_DIR = os.environ.get("CAMELS_OUT", "data_cache")
FINAL = os.environ.get("CAMELS_OUTFILE", os.path.join(OUT_DIR, "snapshot_014.hdf5"))

os.makedirs(OUT_DIR, exist_ok=True)
step = -(-TOTAL // CHUNKS)  # ceil division
lock = threading.Lock()
errors = []


def fetch(i):
    start = i * step
    end = min((i + 1) * step - 1, TOTAL - 1)
    out = os.path.join(OUT_DIR, f"chunk_{i}.bin")
    req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}", "User-Agent": "dsh-laniakea"})
    try:
        with urllib.request.urlopen(req, timeout=120) as resp, open(out, "wb") as fh:
            while True:
                b = resp.read(1024 * 1024)
                if not b:
                    break
                fh.write(b)
        got = os.path.getsize(out)
        exp = end - start + 1
        print(f"[chunk {i}] {got}/{exp} bytes")
        if got != exp:
            with lock:
                errors.append(f"chunk {i} size mismatch {got} != {exp}")
    except Exception as exc:  # noqa: BLE001
        with lock:
            errors.append(f"chunk {i} error: {exc}")
        print(f"[chunk {i}] ERROR {exc}")


threads = [threading.Thread(target=fetch, args=(i,)) for i in range(CHUNKS)]
for t in threads:
    t.start()
for t in threads:
    t.join()

if errors:
    print("ERRORS:", errors)
    raise SystemExit(1)

# Concatenate in order.
with open(FINAL, "wb") as out:
    for i in range(CHUNKS):
        with open(os.path.join(OUT_DIR, f"chunk_{i}.bin"), "rb") as c:
            out.write(c.read())

final_size = os.path.getsize(FINAL)
print(f"合并完成: {final_size} bytes (目标 {TOTAL})")
print("SIZE OK" if final_size == TOTAL else "SIZE MISMATCH")
