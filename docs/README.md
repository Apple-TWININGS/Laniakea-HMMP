# docs/ 索引

> **为什么要这份索引**：`docs/` 有 21 份文档（含本索引）+ 一个 375 文件的产物目录。文件名里既有
> `ERRATA_FORMULAS.md` 这种"正文公式有已知问题"的，也有 `SALVAGE_2M3.md` 这种"某条线塌了之后
> 还能留下什么"的。外部读者（评审人、合作者、三个月后的自己）**无法从文件名判断哪份是定稿、
> 哪份是工作笔记**，最坏的结果是把草稿当结论引用，或者看到 `ERRATA` 就以为正文公式还没修。
>
> **状态一栏只引用文档自己的自述**（原文在文首的 `**Status:**` / `**Decided ...**` 里），
> 没有自述的写 `—`，不替作者判断。

## 命名：算子叫 Laniakea-HMMP，与超星系团无关

算子和手稿都叫 **Laniakea-HMMP**，这是它们唯一的名字。这个名字**与拉尼亚凯亚超星系团无关**：
它来自作者更早的一个项目（那个项目里确实用到超星系团目录），算子沿用了它。
本仓库的任何结果都不依赖这一点。

**2026-09-22 定稿：是否改名过一次 Diff-BH，已回滚。** 审稿人给的是二选一
（改名，**或**在 intro 里一句话说清它跟超星系团的关系）。只改论文不改代码会把一处不一致
换成另一处；连代码一起改则会让 `v1.0`–`v1.5` 全部 tag 和 ~190 份已提交日志里的路径失效。
所以保留名字 + 一句话说明。详情见 `CHECKS.md` 第 12 条。

> 真正的**拉尼亚凯亚超星系团**引用是另一回事，未动：`scripts/fetch_laniakea_galaxies.py`、
> “Laniakea galaxy fetch” 适配器，以及 `PAPER_CLAIMS.md` 里已撤回的 3.2σ Laniakea-flow 声称。
> 那些都不属于本论文的任何结果。

## 先读这四份

| 文档 | 是什么 | 状态 |
|---|---|---|
| [`REPRODUCTION.md`](REPRODUCTION.md) | 手稿里每个数字/图怎么产生：命令、config、产物路径 | — |
| [`PROVENANCE.md`](PROVENANCE.md) | **数字 → 产物** 的完整映射索引（999 行） | — |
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
| [`EXPERIMENT_E7.md`](EXPERIMENT_E7.md) | E7：受控几何的单 cell 实验 | **RUN 并已收尾（2026-09-22）**：K 有上界，但常数通不过几何留出测试（球壳违反 13/90） |

## 决策与范围（"为什么不做某事"）

| 文档 | 是什么 | 状态 |
|---|---|---|
| [`VENUE_DECISION.md`](VENUE_DECISION.md) | 投哪：一篇论文 + ApJS + arXiv 预印本 | **Decided 2026-09-13**（自述） |
| [`SALVAGE_2M3.md`](SALVAGE_2M3.md) | 2M3 那条线塌了之后，逐类结果按依赖关系分类：什么能留 | 2026-09-12 撰写 |
| [`NEXT_DIRECTIONS_COSMOLOGY.md`](NEXT_DIRECTIONS_COSMOLOGY.md) | HMMP 算子在宇宙学模拟里还能做什么 | 2026-09-12 撰写 |
| [`NEXT_DIRECTIONS_ML.md`](NEXT_DIRECTIONS_ML.md) | 能不能去**机器学习会议**：为什么周期边界/tree-PM 不是 ICML 方向，以及真正可行的四个方向（各附可证伪的第一步） | 2026-09-22 撰写 |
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
| `paper.tex` | **AAS 版**（`aastex631`，ApJS 投稿用）—— **唯一真相源** |
| `paper_icml.tex` | **ICML 版**（格式版本，不是投稿版本 —— 见 `VENUE_DECISION.md`），由 `scripts/make_icml_version.py` **派生** |
| `appendices.tex` | 附录，由两边共用 |

`paper_icml.tex` **不入库**（gitignored），因为它是一条命令就能重建的派生件。因此：

> **一个新克隆里根本没有这个文件。** 要对账先生成它：

```bash
python scripts/make_icml_version.py      # 重建 paper_icml.tex
python scripts/check_version_consistency.py
```

**当前状态（2026-09-21 修正）：漂移为 0。**
`check_version_consistency.py` 报 `OK: every number in paper_icml.tex also appears in paper.tex`。
此前报告的 6 个只存在于 ICML 源的数字（2.2×3、1.64×2、0.12、0.71、0.34、0.18）
是两件事叠在一起：派生件落后一个修订（**重新生成即修**），以及生成器
`make_icml_version.py` 里一处 stub 文案漏了 `r` 前缀（`\r` 被当成回车符，打断了一处
`Appendix~\ref{...}` 交叉引用，而且**编译不报错**）。两者都已修。

**仍约束：修改 `paper.tex` 后必须重新生成 `paper_icml.tex`。** CI 已把这一步写进
`Content gates` 之前，所以忘记重生成不会再静默地漏过去。生成后该闸门能看到的
主要是**生成器里手写的那几段文字**（摘要、Related Work、stub 文案）—— 它们不是
从 `paper.tex` 拷来的，也就是会过期的地方（2026-09-21 那次 `1.64` 就是）。
