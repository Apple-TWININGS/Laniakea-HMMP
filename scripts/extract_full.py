"""Extract the FULL 16.7M-particle CAMELS snapshot into a contract .npz (no subsampling),
for a large-scale comparison against the 2.3M subset. Uses a coarse CIC grid (grid_n=192)
so the density estimation fits in memory.
"""
import os
import numpy as np
from laniakea_hmmp.data.camels import CamelsSnapshotAdapter

ad = CamelsSnapshotAdapter(
    "data_cache/snapshot_014.hdf5",
    max_particles=None,  # all 16.7M
    grid_n=192,
    sigma=2.0,
    save_npz="data_cache/camels_full_16M7.npz",
)
out = ad.load()
print("full shape:", out["pos"].shape)
print("box_len:", out["box_len"], "mass mean:", out["mass"].mean())
print("npz size:", round(os.path.getsize("data_cache/camels_full_16M7.npz") / 1e6), "MB")
