"""Command-line training / evaluation entry point (``laniakea-train``)."""

from __future__ import annotations

import argparse
import json
import os

import torch

from .evaluator import evaluate
from .trainer import TrainConfig, Trainer


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train/evaluate HMMP or a baseline.")
    parser.add_argument("--config", default=None, help="optional YAML config path")
    parser.add_argument("--model", default="hmmp")
    parser.add_argument("--n-particles", type=int, default=5000)
    parser.add_argument("--grid-n", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--lambda1", type=float, default=0.1)
    parser.add_argument("--lambda2", type=float, default=0.01)
    parser.add_argument("--no-learned", action="store_true")
    parser.add_argument("--quadrupole", action="store_true", help="enable quadrupole far-field term (off by default)")
    parser.add_argument("--topo-method", default="auto")
    parser.add_argument("--device", default=None)
    parser.add_argument("--n-perm", type=int, default=1000)
    parser.add_argument("--out", default="outputs/results.json")
    args = parser.parse_args(argv)

    cfg = TrainConfig(
        model=args.model,
        n_particles=args.n_particles,
        grid_n=args.grid_n,
        seed=args.seed,
        epochs=args.epochs,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        n_layers=args.n_layers,
        k=args.k,
        lambda1=args.lambda1,
        lambda2=args.lambda2,
        use_learned=not args.no_learned,
        use_quadrupole=args.quadrupole,
        topo_method=args.topo_method,
        device=args.device,
    )

    if args.config and os.path.exists(args.config):
        import yaml

        with open(args.config, encoding="utf-8") as fh:
            overrides = yaml.safe_load(fh) or {}
        for k, v in overrides.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)

    trainer = Trainer(cfg)
    result = trainer.train()
    model = result["model"]
    data = result["data"]
    device = trainer.device

    metrics = evaluate(model, data, device, n_perm=args.n_perm, seed=args.seed)
    metrics["final_val_mse"] = result["final_val_mse"]
    metrics["model"] = args.model
    metrics["n_particles"] = args.n_particles
    metrics["epochs"] = args.epochs

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
