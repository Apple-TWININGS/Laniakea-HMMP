# docs/ 索引

> **为什么要这份索引**：`docs/` 有 19 份文档 + 一个 375 文件的产物目录。文件名里既有
> `ERRATA_FORMULAS.md` 这种"正文公式有已知问题"的，也有 `SALVAGE_2M3.md` 这种"某条线塌了之后
> 还能留下什么"的。外部读者（评审人、合作者、三个月后的自己）**无法从文件名判断哪份是定稿、
> 哪份是工作笔记**，最坏的结果是把草稿当结论引用，或者看到 `ERRATA` 就以为正文公式还没修。
>
> **状态一栏只引用文档自己的自述**（原文在文首的 `**Status:**` / `**Decided ...**` 里），
> 没有自述的写 `—`，不替作者判断。

## 先读这四份

| 文档 | 是什么 | 状态 |
|---|---|---|
| [`REPRODUCTION.md`](REPRODUCTION.md) | 手稿里每个数字/图怎么产生：命令、config、产物路径 | — |
| [`PROVENANCE.md`](PROVENANCE.md) | **数字 → 产物** 的完整映射索引（1254 行） | — |
| [`PAPER_CLAIMS.md`](PAPER_CLAIMS.md) | 从"想核对哪个 claim"跳到对应文档的入口表 | — |
| [`CHECKS.md`](CHECKS.md) | 每个 check 是什么、以及**还没解决的是什么** | 含未决项（自述 "what is still open"） |

## 数字的账本（改手稿前先看这里）

| 文档 | 是什么 | 状态 |
|---|---|---|
| [`POSTD8_RECONCILIATION.md`](POSTD8_RECONCILIATION.md) | **每个手稿数字的「旧 vs 新」对照台账**。缺陷 D8 改了树，凡经过它的数字都必须重测；这份文档存在的目的就是让更新手稿"机械可做、不可能靠记忆" | 实测于 2026-09-13（4×A800） |
| [`DERIVATION.md`](DERIVATION.md) | HMMP 多极误差界（Prop 3.1）的推导留痕 | — |
| [`provenance/`](provenance/) | 产物仓库（375 个文件：artifacts / leakfree_control / sampled_validation + 日志） | — |

## 缺陷与勘误

| 文档 | 是什么 | 状态 |
|---|---|---|
| [`DEFECT_D8_cell_centres.md`](DEFECT_D8_cell_centres.md) | 八叉树记录的 cell centre 整体偏移了整整一个格子（D8） | **confirmed, reproduced, root-caused, and FIXED in the default path**（自述） |
| [`ERRATA_FORMULAS.md`](ERRATA_FORMULAS.md) | 对已投稿手稿的**公式级**审计（含正文内部矛盾） | 2026-09-13 撰写 |
| [`D2_ACCEPTANCE_CRITERION_BOUNDARY.md`](D2_ACCEPTANCE_CRITERION_BOUNDARY.md) | D2：接受判据有没有实际失效边界 | 实测于 2026-09-13（post-D8） |
| [`R1_R2_DECISION.md`](R1_R2_DECISION.md) | R1/R2：重建方向的两次对抗性新颖性核查 + 一次测量 | 2026-09-13 |

## 复现与重跑

| 文档 | 是什么 | 状态 |
|---|---|---|
| [`REPRODUCTION.md`](REPRODUCTION.md) | 复现指南（命令 / 依赖 / 预期） | — |
| [`GPU_RERUN_CHECKLIST.md`](GPU_RERUN_CHECKLIST.md) | D8 之后必须在 GPU 上重测的全部项目 | 2026-09-13 撰写 |
| [`RERUN_PLAN.md`](RERUN_PLAN.md) | 一轮 GPU 战役的重跑计划（含 Tier/成本/状态表） | 含状态表 |
| [`EXPERIMENT_E7.md`](EXPERIMENT_E7.md) | E7：受控几何的单 cell 实验 | **specification only, not yet run**（自述） |

## 决策与范围（"为什么不做某事"）

| 文档 | 是什么 | 状态 |
|---|---|---|
| [`VENUE_DECISION.md`](VENUE_DECISION.md) | 投哪：一篇论文 + ApJS + arXiv 预印本 | **Decided 2026-09-13**（自述） |
| [`SALVAGE_2M3.md`](SALVAGE_2M3.md) | 2M3 那条线塌了之后，逐类结果按依赖关系分类：什么能留 | 2026-09-12 撰写 |
| [`NEXT_DIRECTIONS_COSMOLOGY.md`](NEXT_DIRECTIONS_COSMOLOGY.md) | HMMP 算子在宇宙学模拟里还能做什么 | 2026-09-12 撰写 |
| [`ANONYMITY.md`](ANONYMITY.md) | 双盲投稿的匿名化操作指南 | — |

## 文献

| 文档 | 是什么 | 状态 |
|---|---|---|
| [`literature_check_2026-09-12.md`](literature_check_2026-09-12.md) | ~100 条查询表述的文献核查（声称的结论都 fetch 过 URL） | 检索日 2026-09-12 |
| [`LIT_CHECK_TODO.md`](LIT_CHECK_TODO.md) | 待人工完成的文献核查（需校园网） | 未完成（自述 "outstanding"） |

---

## 两个 `.tex` 源：读之前必须知道的事

本仓库有**两个**论文源，且它们是**同一篇论文的两种排版**（见 `VENUE_DECISION.md`）：

| 文件 | 用途 |
|---|---|
| `paper.tex` | **AAS 版**（`aastex631`，ApJS 投稿用） |
| `paper_icml.tex` | **ICML 版**（格式版本，不是投稿版本 —— 见 `VENUE_DECISION.md`） |
| `appendices.tex` | 附录，由两边共用 |

⚠️ **它们目前不一致，且这不是"格式差异"。** `scripts/check_version_consistency.py`（仓库自带的
一致性闸门）报告 ICML 源里有 **6 个数字**在 AAS 源里根本不存在：

```
DRIFT: 6 numeric token(s) appear only in paper_icml.tex:
   2.2  x3     1.64 x2     0.12 x1     0.71 x1     0.34 x1     0.18 x1
```

进一步核对（2026-09-21）：`paper.tex`/`appendices.tex` 最后改于 09-18 的 review-response 提交
（`2f73958`，含 "real-data gradient, corrected tail"），而 `paper_icml.tex` 停在 09-17。
D8 之后的更正值（如 `8.5×10⁵`、`1.8×10⁵`）在 AAS 版里存在、在 ICML 版里**一个都没有**；
同一张表 `order (list fixed)` 一行两边的数字也不一致。

**结论：ICML 版落后一个修订。** 要同步请以 `POSTD8_RECONCILIATION.md` 的"旧 vs 新"台账为准
（它就是为这件事写的），改完两个源都重新跑一遍 `scripts/check_version_consistency.py`。
