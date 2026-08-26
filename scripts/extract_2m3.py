"""Extract a 2.3M-particle subset of the CAMELS snapshot into a small contract .npz,
so it can be uploaded to the A800 quickly instead of the full 1.7GB HDF5."""
import numpy as np
from laniakea_hmmp.data.camels import CamelsSnapshotAdapter

ad = CamelsSnapshotAdapter(
    "data_cache/snapshot_014.hdf5",
    max_particles=2_300_000,
    grid_n=64,
    sigma=2.0,
    save_npz="data_cache/camels_2M3.npz",
)
out = ad.load()
print("subset shape:", out["pos"].shape)
print("box_len:", out["box_len"], "mass mean:", out["mass"].mean())
import os

print("npz size:", round(os.path.getsize("data_cache/camels_2M3.npz") / 1e6), "MB")
