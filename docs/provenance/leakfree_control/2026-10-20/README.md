# 2026-10-20 leak-free run set

This is the complete set behind the 2026-10-20 re-check. All runs use the **leak-free**
`Laniakea-session` checkout, `camels_2M3.npz`, and a single A800 80 GB.

## Code and environment snapshot

| Item | Value |
|---|---|
| `src/laniakea_hmmp/data/graph.py` | SHA-256 `06b07c002e467bb5d5c52fbbdd5846ababaf0c463279c9154d1b8303b41f21b3` (modified 2026-09-13 08:02) |
| `scripts/benchmark_baselines.py` | SHA-256 `3272592290234c1773107600d61aff1b133253c0d59e08d24086b6f786a8d8e3` |
| `camels_2M3.npz` | SHA-256 `0242ddf684c37c32ef809906a84d5039e960ed9ca1e19b67fd00a72f52ad2156` |
| Python / torch / numpy | 3.10.8 / 2.1.2+cu121 / 1.26.3 |
| Instance | AutoDL A800 80 GB (port 45932), `Laniakea-session` |

## Commands

100K, 100 epochs, seeds 0/1/2, all five models:

```bash
python scripts/benchmark_baselines.py --npz /root/autodl-tmp/camels_2M3.npz \
  --n 100000 --epochs 100 --hidden 128 --layers 3 --grid-n 256 --seed <0|1|2> \
  --models hmmp,graph_transformer,uvnet3d,graphsage,clustergcn \
  --out baseline_100k_100ep_leakfree_seed<seed>.json
```

500K / 1M, 100 epochs, seeds 0/1, three meaningful models:

```bash
python scripts/benchmark_baselines.py --npz /root/autodl-tmp/camels_2M3.npz \
  --n <500000|1000000> --epochs 100 --hidden 128 --layers 3 --grid-n 256 --seed <0|1> \
  --models hmmp,graph_transformer,clustergcn \
  --graph-cache /root/autodl-tmp/graph_cache_scale \
  --out baseline_<N>_100ep_leakfree_seed<seed>.json
```

30-epoch rerun (seed 0): `--epochs 30 --models hmmp,graph_transformer,...` (the same run is also
stored as `ab_leakfree_100k_30ep_seed0.json`).

## 100K / 100 epochs / 3 seeds — means

| model | test | test_at_best_val | best_val | power spectrum |
|---|---:|---:|---:|---:|
| HMMP | **0.030882** | 0.030020 | 0.029659 | 0.039959 |
| Graph Transformer | 0.031377 | **0.029230** | **0.028815** | **0.026476** |
| ClusterGCN | 0.032192 | 0.032196 | 0.031660 | **0.000473** |
| U-Net3D | 0.48936 | 0.34092 | 0.33880 | 0 |
| GraphSAGE | 44.6086 | 44.6086 | 44.5960 | 0 |

HMMP beats the transformer in **2 of 3 seeds on each metric**, but the means flip by statistic:
it is ahead on `test`, behind on `test_at_best_val` and `best_val`, and behind on the power
spectrum. The transformer is better on the spectrum than HMMP, and ClusterGCN is far better still.

## 500K / 1M / 100 epochs / 2 seeds — means

| N | model | test | test_at_best_val | best_val | power spectrum |
|---|---|---|---:|---:|---:|---:|
| 500K | HMMP | **0.028733** | **0.027238** | **0.027592** | 0.182589 |
| 500K | Graph Transformer | 0.031969 | 0.031955 | 0.032126 | **0.015279** |
| 500K | ClusterGCN | 0.032288 | 0.032287 | 0.032474 | **0.000293** |
| 1M | HMMP | **0.026364** | **0.026364** | **0.026517** | 0.163590 |
| 1M | ClusterGCN | 0.032294 | 0.032292 | 0.032494 | **0.000351** |
| 1M | Graph Transformer | **OOM** (79 GiB cap) | — | — | — |

- 500K: HMMP wins test MSE by **1.11×** (0.031969 / 0.028733) but loses the power spectrum by
  **12×** (0.182589 / 0.015279); ClusterGCN's spectrum is 0.000293.
- 1M: HMMP wins test MSE by **1.22×** against ClusterGCN (0.032294 / 0.026364) but loses the
  power spectrum by **466×** (0.163590 / 0.000351, nearly three orders of magnitude). The
  transformer OOMs at 1M, so the 1M spectrum comparison is against ClusterGCN, not the transformer.

## 100K / 30 epochs / seed 0 — rerun

| model | test | test_at_best_val | best_val | power spectrum |
|---|---:|---:|---:|---:|
| HMMP | 0.034844 | **0.031787** | **0.031454** | 0.011413 |
| Graph Transformer | **0.033541** | 0.031839 | 0.031614 | **0.008065** |

Again split by statistic: HMMP loses `test`, wins `test_at_best_val` and `best_val`, loses the
spectrum.

## Ceiling on the same 100K split

| predictor | val MSE |
|---|---:|
| constant mean (floor) | 0.033038 |
| position-only kNN, k=8 | **0.000672** (0.020× floor) |
| linear on `[|v|, local_velocity_dispersion]` | 0.015632 (R² 0.507) |
| train-only 256³ cell mean | 0.030436 |

A training-free position kNN is ~45–50× better than every GNN here. The target is essentially
determined by the input positions (see D1c); model ranking on this target is not a capability
measurement. That is the deeper reason the comparison stays withdrawn.

## Pre-fix A/B (not part of this leak-free set)

`ab_leaky_100k_30ep_seed0.json` is under `../withdrawn_pre_fix/`. It was run from the **pre-fix**
`Laniakea-HMMP` checkout (`rho = true_density`, the leak), so it is not leak-free evidence; it is
kept to show what the old code did at the same seed. Even there, seed 0 did not give a clean HMMP
sweep (test: GT 0.031893 vs HMMP 0.032124; best-val: HMMP 0.031791 vs GT 0.032095; spectrum:
HMMP 0.007885 vs GT 0.009836). The old "HMMP first" memory is a combination of the leaky code,
different seeds/metrics/instances.

## Conclusion

No configuration wins both MSE and the power spectrum at any size tested. The operator is ahead on
MSE at 500K/1M, but its power-spectrum error is 12× worse than the transformer at 500K and 466×
worse than ClusterGCN at 1M; at 100K the 3-seed means flip by statistic. The 1M transformer OOM is
recorded rather than hidden, and the training-free kNN ceiling shows why no model comparison on this
target can be a capability claim.
