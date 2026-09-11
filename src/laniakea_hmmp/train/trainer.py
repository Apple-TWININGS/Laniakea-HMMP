"""Training loop for HMMP and baselines."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from ..data.synthetic import generate_particle_cloud
from ..models.losses import compute_loss
from ..models.baselines import get_baseline
from ..models.hmmp import HMMP


@dataclass
class TrainConfig:
    model: str = "hmmp"
    n_particles: int = 5000
    grid_n: int = 64
    seed: int = 0
    epochs: int = 50
    lr: float = 1e-3
    hidden_dim: int = 64
    n_layers: int = 3
    k: int = 8
    batch_size: int = 1
    lambda1: float = 0.1
    lambda2: float = 0.01
    use_learned: bool = True
    use_quadrupole: bool = False
    theta: float = 0.5
    topo_method: str = "auto"
    edge_chunk: int | None = None
    use_checkpoint: bool = False
    max_interactions: int | None = None
    lr_schedule: str = "none"  # none | cosine
    density_weighted: bool = False  # upweight high-density peaks in the density loss
    use_transformer: bool = False
    transformer_layers: int = 2
    transformer_heads: int = 4
    device: str | None = None
    log_every: int = 5
    history: dict = field(default_factory=dict)


def _make_model(cfg: TrainConfig) -> nn.Module:
    if cfg.model.lower() == "hmmp":
        return HMMP(
            node_dim=2,
            hidden_dim=cfg.hidden_dim,
            n_layers=cfg.n_layers,
            use_learned=cfg.use_learned,
            use_quadrupole=cfg.use_quadrupole,
            max_leaf=16,
            max_depth=20,
            theta=getattr(cfg, "theta", 0.5),
            edge_chunk=cfg.edge_chunk,
            use_checkpoint=cfg.use_checkpoint,
            max_interactions=cfg.max_interactions,
            use_transformer=cfg.use_transformer,
            transformer_layers=cfg.transformer_layers,
            transformer_heads=cfg.transformer_heads,
        )
    return get_baseline(cfg.model, node_dim=2, hidden_dim=cfg.hidden_dim, n_layers=cfg.n_layers)


class Trainer:
    """Small, self-contained trainer that works on CPU and GPU."""

    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        device = cfg.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(device)

    def _make_batch(self, seed_offset: int = 0):
        particles = generate_particle_cloud(
            n_particles=self.cfg.n_particles, grid_n=self.cfg.grid_n, seed=self.cfg.seed + seed_offset
        )
        from ..data.graph import construct_cosmic_graph

        g = construct_cosmic_graph(particles, k=self.cfg.k)
        d = {k: v.to(self.device) for k, v in g.items()}
        d["center"] = d["pos"].mean(0).detach()
        d["size"] = float((d["pos"].max(0).values - d["pos"].min(0).values).max().item())
        # Target is log-density.
        d["target"] = torch.log1p(d["true_density"].clamp_min(1e-6)).float()
        d["box_len"] = particles.get("box_len", 100.0)
        return d

    def train(self, data: dict | None = None) -> dict:
        cfg = self.cfg
        model = _make_model(cfg).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=1e-4)
        # Optional cosine-annealing LR decay (warmup-free): high LR to find the basin,
        # then anneal toward a floor so the final epochs pin the lower minimum.
        sched = None
        if cfg.lr_schedule == "cosine":
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs, eta_min=5e-5)
        if data is None:
            data = self._make_batch(0)
        else:
            # Keep on the right device and ensure target = log1p(density).
            data = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v) for k, v in data.items()}
            if "target" not in data:
                data["target"] = torch.log1p(data["true_density"].clamp_min(1e-6)).float()
        n = data["pos"].shape[0]

        history = {"epoch": [], "train_loss": [], "val_loss": [], "time": []}
        t_start = time.time()

        # Split nodes into train/val by masking edges (predict on held-out nodes).
        perm = torch.randperm(n, device=self.device)
        val_mask = torch.zeros(n, dtype=torch.bool, device=self.device)
        val_mask[perm[: max(1, n // 10)]] = True
        train_mask = ~val_mask

        for epoch in range(cfg.epochs):
            model.train()
            opt.zero_grad()
            out = model(data["pos"], data["mass"], data["x"], data["edge_index"], data["center"], data["size"])
            pred_log_density, far_acc, _n_int = out if isinstance(out, tuple) else (out, None, None)

            target = data["target"]
            losses = compute_loss(
                pred_log_density[train_mask],
                target[train_mask],
                acc=far_acc.float() if far_acc is not None else torch.zeros(n, 3, device=self.device),
                mass=data["mass"],
                velocity=data["velocity"],
                lambda1=cfg.lambda1,
                lambda2=cfg.lambda2,
                topo_method=cfg.topo_method,
                density_weighted=cfg.density_weighted,
            )
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            opt.step()
            if sched is not None:
                sched.step()

            # Validation MSE on held-out nodes.
            model.eval()
            with torch.no_grad():
                v_out = model(data["pos"], data["mass"], data["x"], data["edge_index"], data["center"], data["size"])
                v_pred = v_out[0] if isinstance(v_out, tuple) else v_out
                val_mse = nn.functional.mse_loss(v_pred[val_mask], target[val_mask]).item()
            history["epoch"].append(epoch + 1)
            history["train_loss"].append(losses["total"].item())
            history["val_loss"].append(val_mse)
            history["time"].append(time.time() - t_start)

            if (epoch + 1) % cfg.log_every == 0 or epoch == 0:
                lr_now = opt.param_groups[0]["lr"]
                print(
                    f"epoch {epoch+1:4d}/{cfg.epochs}  lr={lr_now:.2e}  "
                    f"train={losses['total'].item():.4f}  val_mse={val_mse:.4f}",
                    flush=True,
                )

        final_val = history["val_loss"][-1]
        print(f"Done. final val_mse={final_val:.4f}  ({time.time()-t_start:.1f}s)", flush=True)
        return {"model": model, "history": history, "final_val_mse": final_val, "data": data}
