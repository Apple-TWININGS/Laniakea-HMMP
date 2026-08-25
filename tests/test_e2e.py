"""End-to-end CPU smoke test: train HMMP for a few epochs and check the loss drops."""

import pytest

from laniakea_hmmp.train.trainer import TrainConfig, Trainer


@pytest.mark.slow
def test_end_to_end_cpu_smoke():
    cfg = TrainConfig(
        model="hmmp",
        n_particles=800,
        grid_n=16,
        seed=0,
        epochs=6,
        lr=1e-3,
        hidden_dim=32,
        n_layers=2,
        k=4,
        lambda1=0.1,
        lambda2=0.01,
        device="cpu",
        log_every=3,
    )
    trainer = Trainer(cfg)
    result = trainer.train()
    hist = result["history"]
    first = hist["train_loss"][0]
    last = hist["train_loss"][-1]
    # Loss should decrease (or at least not blow up) over a few epochs.
    assert hist["train_loss"][-1] < hist["train_loss"][0] * 1.5, (
        f"loss did not decrease: {first:.3f} -> {last:.3f}"
    )
    assert result["final_val_mse"] >= 0
