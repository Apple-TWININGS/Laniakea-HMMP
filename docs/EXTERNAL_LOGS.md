# 库外日志归档：哪些可用、哪些因 OOM 撤回

> **为什么这份表在仓库里，而日志不在。** 论文里若干数字的凭证是 GPU 上的运行日志；这些日志
> 不随仓库分发（体积大、且与那台机器绑定），归档在与仓库同级的 `_withdrawn_logs_Laniakea_20260917/`。
> 但「日志在库外」不该等于「没人知道哪份能用」—— 尤其其中有一批运行**撞上了 CUDA OOM**，
> 那批不足以作为证据。这份表把分类机械地记下来（由日志内容本身判定，不靠回忆）：
> 判据是日志里是否出现 `OutOfMemoryError` / `CUDA out of memory`，以及结尾是
> `wrote …json` / `[eval] …` / `DONE` 这类正常收尾，还是 `SignalException: signal 15` 这类被杀。
>
> ⚠️ **判定为 `OOM 撤回` 的那批不要用来支撑数字。** OOM 时进程被杀，写出的 JSON 可能只覆盖了
> 一部分配置。要用这些量，请走 `docs/POSTD8_RECONCILIATION.md` 里「旧 vs 新」台账中的重测值。

**共 53 个日志：OOM 撤回 11 · 异常终止 2 · 空/无效 1 · 完成 39。**

| 日志 | 大小 | 判定 | 它写出的产物 |

> —— 本列只查了 `outputs/`。**不在 `outputs/` 不等于丢了**：抽样验证那批产物归档在
> `docs/provenance/sampled_validation/`（共 31 个，已入库），下表已逐条标出。初版把它们标成
> 「❗缺失」，那是假警：`tab:sampled` 的证据并未丢失。 |
| --- | --- | --- | --- |
| `1M_campaign.log` | 2980 B | ⛔ OOM 撤回 | `baseline_1M_seed1.json`、`baseline_1M_seed2.json` |
| `1M_loop.log` | 4380 B | ⛔ OOM 撤回 | — |
| `ens0.log` | 3742 B | ⛔ OOM 撤回 | `ens0.json` |
| `ens1.log` | 3742 B | ⛔ OOM 撤回 | — |
| `ens2.log` | 3742 B | ⛔ OOM 撤回 | — |
| `ens3.log` | 3742 B | ⛔ OOM 撤回 | — |
| `probe_clustergcn_h128_l3.log` | 940 B | ⛔ OOM 撤回 | `probe_clustergcn_h128_l3.json` |
| `tr_15M_100.log` | 2843 B | ⛔ OOM 撤回 | — |
| `tr_2M3_15M.log` | 3797 B | ⛔ OOM 撤回 | — |
| `weighted.log` | 2168 B | ⛔ OOM 撤回 | — |
| `weighted_pure.log` | 2797 B | ⛔ OOM 撤回 | — |
| `dist_phys_pk.log` | 4959 B | ⚠️ 异常终止 | — |
| `dist_phys_pk_seed1.log` | 12587 B | ⚠️ 异常终止 | `dist_phys_pk_seed1.json` |
| `seed_loop.log` | 22 B | ⚠️ 空/无效 | — |
| `500k_loop.log` | 1773 B | 完成（写有产物） | `baseline_500k_seed1.json`、`baseline_500k_seed2.json` |
| `dist_100.log` | 4884 B | 完成（JSON 收尾） | — |
| `dist_h256.log` | 4880 B | 完成（JSON 收尾） | `dist_h256.json` |
| `dist_phys.log` | 9276 B | 完成（JSON 收尾） | `dist_phys.json` |
| `dist_phys_pk_plot.log` | 9404 B | 完成 | `dist_phys_pk_plot.json` |
| `dist_phys_pk_seed0.log` | 12006 B | 完成（无显式结束标记） | `dist_phys_pk_seed0.json` |
| `dist_phys_pk_seed2.log` | 9336 B | 完成 | `dist_phys_pk_seed2.json` |
| `dist_tr.log` | 9281 B | 完成（JSON 收尾） | — |
| `e4_seed0_fixed_n2300000_q2048.log` | 1125 B | 完成（写有产物） | `e4_seed0_fixed_n2300000_q2048.json` |
| `e4_seed0_fixed_quad_n2300000_q2048.log` | 1128 B | 完成（写有产物） | `e4_seed0_fixed_quad_n2300000_q2048.json` |
| `e4_seed1_fixed_n2300000_q2048.log` | 1127 B | 完成（写有产物） | `e4_seed1_fixed_n2300000_q2048.json` |
| `e4_seed1_fixed_quad_n2300000_q2048.log` | 1127 B | 完成（写有产物） | `e4_seed1_fixed_quad_n2300000_q2048.json` |
| `e4_seed2_fixed_n2300000_q2048.log` | 1105 B | 完成（写有产物） | `e4_seed2_fixed_n2300000_q2048.json` |
| `e4_seed2_fixed_quad_n2300000_q2048.log` | 1112 B | 完成（写有产物） | `e4_seed2_fixed_quad_n2300000_q2048.json` |
| `e4_seed3_fixed_n2300000_q2048.log` | 1121 B | 完成（写有产物） | `e4_seed3_fixed_n2300000_q2048.json` |
| `e4_seed3_fixed_quad_n2300000_q2048.log` | 1128 B | 完成（写有产物） | `e4_seed3_fixed_quad_n2300000_q2048.json` |
| `e4_seed4_fixed_n2300000_q2048.log` | 1122 B | 完成（写有产物） | `e4_seed4_fixed_n2300000_q2048.json` |
| `e4_seed4_fixed_quad_n2300000_q2048.log` | 1125 B | 完成（写有产物） | `e4_seed4_fixed_quad_n2300000_q2048.json` |
| `exact_sampled_n1000000_q2048.log` | 1040 B | 完成（写有产物） | `docs/provenance/sampled_validation/exact_sampled_n1000000_q2048.json`（**已入库**；不在 `outputs/`，在归档目录里） |
| `exact_sampled_n100000_q2048.log` | 1038 B | 完成（写有产物） | `docs/provenance/sampled_validation/exact_sampled_n100000_q2048.json`（**已入库**；不在 `outputs/`，在归档目录里） |
| `exact_sampled_n2300000_q1024.log` | 1045 B | 完成（写有产物） | `docs/provenance/sampled_validation/exact_sampled_n2300000_q1024.json`（**已入库**；不在 `outputs/`，在归档目录里） |
| `exact_sampled_n2300000_q2048.log` | 1040 B | 完成（写有产物） | `docs/provenance/sampled_validation/exact_sampled_n2300000_q2048.json`（**已入库**；不在 `outputs/`，在归档目录里） |
| `hmmp_pure_200ep.log` | 9333 B | 完成 | `hmmp_pure_200ep.json` |
| `hmmp_pure_200ep_seed1.log` | 9317 B | 完成 | `hmmp_pure_200ep_seed1.json` |
| `hmmp_pure_200ep_seed2.log` | 9316 B | 完成 | `hmmp_pure_200ep_seed2.json` |
| `matched.log` | 5636 B | 完成（写有产物） | `baseline_matched_500000_seed0.json`、`baseline_matched_500000_seed1.json`、`baseline_matched_500000_seed2.json`、`baseline_matched_1000000_seed0.json`、`baseline_matched_1000000_seed1.json`、`baseline_matched_1000000_seed2.json` |
| `probe_cgcn_h64_l2.log` | 534 B | 完成（JSON 收尾） | `probe_cgcn_h64_l2.json` |
| `probe_gt_h32_l3_ec100k.log` | 549 B | 完成（JSON 收尾） | `probe_gt_h32_l3_ec100k.json` |
| `probe_gt_h64_l2_ec100k.log` | 546 B | 完成（JSON 收尾） | `probe_gt_h64_l2_ec100k.json` |
| `probe_gt_h64_l3_ec100k.log` | 549 B | 完成（JSON 收尾） | `probe_gt_h64_l3_ec100k.json` |
| `probe_hmmp_full.log` | 523 B | 完成（JSON 收尾） | `probe_hmmp_full.json` |
| `probe_hmmp_h64_l2.log` | 521 B | 完成（JSON 收尾） | `probe_hmmp_h64_l2.json` |
| `probe_sage_h64_l2.log` | 532 B | 完成（JSON 收尾） | `probe_sage_h64_l2.json` |
| `tr0.log` | 2072 B | 完成（JSON 收尾） | `tr0.json` |
| `tr1.log` | 2075 B | 完成（JSON 收尾） | `tr1.json` |
| `tr2.log` | 2073 B | 完成（JSON 收尾） | `tr2.json` |
| `tr3.log` | 2073 B | 完成（JSON 收尾） | `tr3.json` |
| `tr_1M_100.log` | 2012 B | 完成（JSON 收尾） | `tr_1M_100.json` |
| `tr_2M3_cos.log` | 2011 B | 完成（JSON 收尾） | `tr_2M3_cos.json` |

---

## OOM 那批的原始报错（摘录）

```
1M_campaign.log                    !! graph_transformer FAILED: OutOfMemoryError: CUDA out of memory. Tried to allocate 50.00 MiB. GPU 0 has
1M_loop.log                        torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 490.00 MiB. GPU 0 has a total capacty 
ens0.log                           torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 246.00 MiB. GPU 0 has a total capacty 
ens1.log                           torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 246.00 MiB. GPU 0 has a total capacty 
ens2.log                           torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 246.00 MiB. GPU 0 has a total capacty 
ens3.log                           torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 246.00 MiB. GPU 0 has a total capacty 
probe_clustergcn_h128_l3.log       "error": "OutOfMemoryError: CUDA out of memory. Tried to allocate 17.55 GiB. GPU 0 has a total capacity o
tr_15M_100.log                     torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 248.00 MiB. GPU 0 has a total capacty 
tr_2M3_15M.log                     torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 98.00 MiB. GPU 0 has a total capacty o
weighted.log                       torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 246.00 MiB. GPU 0 has a total capacty 
weighted_pure.log                  torch.cuda.OutOfMemoryError: CUDA out of memory. Tried to allocate 124.00 MiB. GPU 0 has a total capacty 
```

`1M_campaign.log` 值得单独看一眼：它**中途记下了 OOM、但仍跑完了全部 seed**，且日志里写着
`=== FAILED (recorded, not silently dropped) ===` —— 失败被如实记录，没有被静默丢弃。
这一点比多数仓库做得好，值得保留。

