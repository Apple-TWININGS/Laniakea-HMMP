#!/usr/bin/env python
"""Plot the power spectrum of HMMP reconstruction on REAL CAMELS data.

Both the true and reconstructed fields use the NORMALISED density (mean ~1), so
they share units and the curves can be compared directly.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from laniakea_hmmp.data.camels import CamelsSnapshotAdapter
from laniakea_hmmp.data.graph import construct_cosmic_graph
from laniakea_hmmp.evaluate.power_spectrum import power_spectrum
from laniakea_hmmp.train.trainer import TrainConfig, Trainer


def main():
    n = 4000
    ad = CamelsSnapshotAdapter("data_cache/snapshot_014.hdf5", max_particles=20000, grid_n=64, sigma=2.0)
    particles = ad.load()
    rng = np.random.default_rng(0)
    sel = rng.choice(len(particles["pos"]), size=n, replace=False)
    for k in ("pos", "mass", "velocity", "true_density"):
        particles[k] = particles[k][sel]
    g = construct_cosmic_graph(particles, k=8)
    g["center"] = g["pos"].mean(0)
    g["size"] = float((g["pos"].max(0).values - g["pos"].min(0).values).max().item())
    g["box_len"] = float(particles["box_len"])

    cfg = TrainConfig(n_particles=n, epochs=40, hidden_dim=32, n_layers=3, k=8, use_quadrupole=False, device="cpu", log_every=99)
    t = Trainer(cfg)
    r = t.train(data={k: v for k, v in g.items() if k != "box_len"})
    m = r["model"]
    m.eval()
    with torch.no_grad():
        out = m(g["pos"], g["mass"], g["x"], g["edge_index"], g["center"], g["size"])
        pred = out[0]

    box = float(particles["box_len"])
    pos_np = g["pos"].detach().cpu().numpy()
    # Reconstructed density: pred is log(1+rho) -> rho = expm1(pred). Clip to a small positive.
    dens = np.expm1(pred.detach().cpu().numpy())
    mp = np.clip(dens, 1e-6, None)
    kp, pp = power_spectrum(pos_np, mp, grid_n=64, box_len=box)
    # True: use the NORMALISED density field as the "mass" weight (same units as pred rho).
    kt, pt = power_spectrum(pos_np, particles["true_density"].astype(np.float32), grid_n=64, box_len=box)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.loglog(kt, pt, "o-", label="CAMELS (true)")
    ax.loglog(kp, pp, "s--", label="HMMP reconstructed")
    ax.set_xlabel("k (h/Mpc)")
    ax.set_ylabel("P(k) (arb.)")
    ax.set_title(f"HMMP on REAL CAMELS data (val MSE={r['final_val_mse']:.3f})")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    os.makedirs("outputs/figures", exist_ok=True)
    fig.savefig("outputs/figures/real_ps.png", bbox_inches="tight", dpi=130)
    print(f"[real] val_mse={r['final_val_mse']:.4f}  wrote outputs/figures/real_ps.png")


if __name__ == "__main__":
    main()
