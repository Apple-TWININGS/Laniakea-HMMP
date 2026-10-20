# Withdrawn: the 2026-10-19 100K/30-epoch run (pre-fix, leaky code)

This directory holds a run that was briefly treated as a **leak-free** 30-epoch control and was
then found to have been executed from the **pre-fix** checkout.

## Why it is here

The screenshot's shell prompt ends in `~/autodl-tmp/Laniakea-HMMP#`. That copy's
`src/laniakea_hmmp/data/graph.py` still contains the leaky feature construction:

```python
rho = true_density
vel_disp = velocity.std(dim=0, keepdim=True).expand_as(velocity).norm(dim=1, keepdim=True)
x = torch.cat([torch.log1p(rho).unsqueeze(1), vel_disp], dim=1)
```

i.e. `log1p(true_density)` is a node feature and the regression target is `log1p(true_density)`.
The leak-free copy is `~/autodl-tmp/Laniakea-session` (fixed 2026-09-12/13, feature
`local_velocity_dispersion`), and the 2026-10-20 rerun uses that one.

## What the files are

| File | Meaning |
|---|---|
| `2026-10-19_baseline_100k_30ep_console.jpg` | The console screenshot. It prints `hmmp test_mse=0.0316 best_val=0.0313` and `graph_transformer test_mse=0.0322 best_val=0.0314`, i.e. HMMP ahead at this seed on the leaky code. |
| `baseline_100k_30ep_2026-10-19.json` | A transcription of that console output (4 decimal places). The remote JSON was not pulled; this is not an artifact. |
| `ab_leaky_100k_30ep_seed0.json` | A 2026-10-20 A/B run from the same pre-fix checkout (`rho = true_density`), seed 0, 30 epochs, HMMP + Graph Transformer. It is **not** leak-free. At seed 0 it did not give a clean HMMP sweep: test GT 0.031893 vs HMMP 0.032124; best-val HMMP 0.031791 vs GT 0.032095; spectrum HMMP 0.007885 vs GT 0.009836. Kept as the A/B comparison for the leak-free run in `../leakfree_control/2026-10-20/`. |

## Status

**WITHDRAWN — do not cite as leak-free evidence.** It is kept only so the discrepancy between
the pre-fix runs (where the operator was often first) and the leak-free runs (where the ranking
moves with seed and statistic) stays legible. It is not evidence that the operator wins or loses.

The leak-free statements live in `docs/PROVENANCE.md` §3.0 and use only
`docs/provenance/leakfree_control/`.
