# Provenance index

Every quantitative claim in `paper.tex` mapped to the artifact that produced it, plus the
launch command and the run duration wherever those were recoverable.

**Why this file exists.** During the ICML conversion a number in the paper — the "hidden=128
result" `0.025891` in the capacity paragraph of Section 5 — turned out to have **no artifact
anywhere**. It had been written into `paper.tex` as prose, and because `train_real_dist.py`
recorded only metrics and not its configuration, no finished run could be attributed to a hidden
width after the fact. Finding it required an exhaustive search of two GPU instances, their shell
histories and 147 result JSONs, and it still could not be traced. This index is the fix: a number
in the paper either maps to a file here or it does not belong in the paper.

Related fix: `train_real_dist.py` and `train_real.py` now write a `config` dict and a
`config_id` string into every result JSON, so a run can never again become unattributable.

---

## 1. Log ↔ artifact index

The raw training logs are archived beside this file. Wall-clock is from the log's first torchrun
timestamp to the file's last write.

| Artifact | Log | World size | Epochs | Result | Wall-clock |
|---|---|---|---|---|---|
| `outputs/dist_2ep.json` | (not archived) | 4 | 2 | 0.508186 | — |
| `outputs/dist_20ep.json` | (not archived) | 4 | 20 | 0.040763 | — |
| `outputs/dist_100ep.json` | `run_log.txt` | 4 | 100 | 0.026093 | 2026-08-26 19:11:59 → 19:30 (~18 min) |
| `outputs/dist_h256.json` | `dist_h256.log` | 4 | 100 | 0.025888 | 2026-09-03 12:27:32 → 12:49 (~22 min) |
| `outputs/dist_6card_100ep.json` | `dist_100.log` | **6** | 100 | 0.025359 | 2026-08-26 23:26:03 → 23:40 |
| `outputs/dist_phys.json` | `dist_phys.log` | 4 | 200 | 0.025364 | 2026-08-31 |
| `outputs/dist_phys_pk_seed{0,1,2}.json` | `dist_phys_pk_seed{0,1,2}.log` | 4 | 200 | 0.022372 / 0.023005 / 0.022462 | 2026-09-03 |
| `outputs/hmmp_pure_200ep{,_seed1,_seed2}.json` | `hmmp_pure_200ep{,_seed1,_seed2}.log` | 1 | 200 | 0.023769 / 0.023421 / 0.022874 | 2026-09-06/07 |
| `outputs/tr_2M3_cos.json` | `tr_2M3_cos.log` | 1 | 100 | 0.025244 | 2026-08-26 21:38 |
| `outputs/tr_2M3_15M.json` | `tr_2M3_15M.log` | 1 | 100 | (on instance only, not pulled) | 2026-08-26 21:40 |
| `outputs/tr{0,1,2,3}.json` | `tr{0,1,2,3}.log` | 1 | 100 | 0.024868 / 0.024776 / 0.025449 / 0.024901 | 2026-08-26 18:54 |
| `outputs/dist_phys_weighted.json` | `weighted.log` | 4 | 200 | 0.022965 | 2026-09-11 14:36 |
| `outputs/{matched,1M_loop,500k_loop}.log` | — | 1 | 100 | baseline campaigns | 2026-09-11 |

A caveat that travels with every row above except where noted: **the log records
`world_size`, `epochs` and `n_particles`, but not `hidden` or `layers`.** The hidden width is
known only where it survives in the *filename* (`dist_h256`) or in a retained launch script or
shell history entry. This is the defect described in the header.

---

## 2. Paper number → artifact

### Section 4.1 — main result

| Number | Artifact |
|---|---|
| physics-injected 5-seed `0.022539 ± 0.000262` | `dist_phys_pk_seed{0,1,2,3,4}.json` |
| pure multipole 5-seed `0.023759 ± 0.001126` | `hmmp_pure_200ep{,_seed1,_seed2}.json`, `pure_200ep_seed{3,4}.json` |
| ensemble `0.0247` | `tr{0,1,2,3}.json` = 0.024868 / 0.024776 / 0.025449 / 0.024901 (mean 0.024999) — **members committed, prediction arrays not saved; not independently reproducible** |
| `4.3×` stability ratio | derived from the two seed sets above |

### Section 4.2 — baselines

| Scale | Artifact |
|---|---|
| 100K, 5 seeds | `baseline_100k_seed{0..4}.json` |
| 500K, 3 seeds | `baseline_matched_500000_seed{0,1,2}.json` |
| 1M, 3 seeds | `baseline_matched_1000000_seed{0,1,2}.json` |
| 2.3M, 3 seeds | `baseline_2M3_seed{0,1,2}.json` |
| learning-rate sweep | `lrsweep_lr{3e4,1e3,3e3}.json` |
| 2.3M feasibility probe | `probe_{gt_2m3,gt_h64_l2,gt_h64_l3,gt_h32_l3,hmmp_full,hmmp_h64_l2,cgcn_h64_l2,sage_h64_l2}.json` |
| per-seed values of excluded methods | `tab:excluded`, from `baseline_*_seed*.json` |

The 500K and 1M runs were launched by `run_matched.sh` (archived here), the 1M runs also by
`run_1M.sh`. Both are reproduced verbatim in this directory, so those two scales have a complete
provenance chain: script → log → JSON.

### Section 4.3 — multipole-order validation

| Number | Artifact |
|---|---|
| `1.171843 ± 0.064655` over 21 settings | `multipole_order_sweep.json` |
| θ ablation `0.0301 / 0.0252 / 0.0251 / 0.0253` | `scaling.json` |
| opening-angle force-error sweep `0.031 … 0.0014` | `scaling.json` |

### Section 4.4 — scaling

| Number | Artifact |
|---|---|
| memory `11.795 / 3.781 GB` at 2.3M | `memory_hmmp_2M3_uncapped.json`, `memory_hmmp_2M3_capped.json` |
| forward-pass times | `scaling.json` |
| training wall-clock ≈54 s/epoch | training logs (see §1) |

### Section 4.5 — power spectrum and force verification

| Number | Artifact |
|---|---|
| pure 100ep `P(k)` `0.171225 ± 0.015784` (n=4) | `tr_nocos_seed{0,1,2,3}.json` |
| pure 200ep `P(k)` five values (n=5) | `hmmp_pure_200ep{,_seed1,_seed2}.json`, `pure_200ep_seed{3,4}.json` |
| physics `P(k)` three values (n=3) | `dist_phys_pk_seed{2,3,4}.json` |
| force `rel 0.019 / cos 0.9998` at N=2000 | `scripts/exact_nbody.py` |
| order-statistics `0.0820 ± 0.0047` | `tr_nocos_seed*.json` |

### Section 5 — discussion

| Number | Artifact |
|---|---|
| cross-simulator `r = 0.0282 / −0.0148` | `cross_astrid_da_100k_measured.json`, `cross_astrid_da_*.json` |
| **capacity: hidden=256 `0.025888`** | `dist_h256.json` + `dist_h256.log` (curve matches value-for-value) |
| **capacity: "hidden=128 `0.025891`"** | ⚠️ **NO ARTIFACT — see §3** |

---

## 3. Known defects

### 3.1 `0.025891` is unattributable

The capacity paragraph of Section 5 compared the wide configuration's `0.025888` against a
"hidden=128 result" of `0.025891`. That number appears in exactly one place in the world:
`paper.tex`. Searches performed:

| Search | Scope | Hits for `0.025891` |
|---|---|---|
| local repository | all `outputs/*.json`, docs, full git history (`git log -S`) | 0 |
| instance A (`-p 45932`) | 59 result JSONs, all logs, `.bash_history` | 0 |
| instance B (`-p 49620`) | 88 result JSONs, all logs, all launch scripts, `.bash_history` | 0 |

`git log -S "0.025891"` shows it was introduced by commit `5544c7b`, which touched **only**
`paper.tex` and added no artifact.

The likely intended number is `dist_100ep.json` = **`0.026093`** — a 4-GPU, 2.3M, 100-epoch run
(`run_log.txt`), the only such run besides `dist_h256` itself and therefore the natural
counterpart. But its hidden width was never recorded, so this is an inference by elimination
rather than a record.

**Either way the capacity conclusion survives**: `0.025888` against `0.026093` is a 0.8%
difference, so doubling the width still buys almost nothing. A re-run with the config-recording
fix settles it definitively.

#### Search log

The audit was run on 2026-09-12 against every storage location that could hold an artifact. All
four locations returned zero hits; the string survives only inside a stale copy of `paper.tex`.

| # | Location | Scope searched | Hits for `0.025891` |
|---|---|---|---|
| 1 | local repository | `outputs/*.json`, `docs/`, `git log -S` across all history | 0 |
| 2 | instance `-p 45932`, `/root/autodl-tmp` | 59 result JSONs, 25 training logs, `.bash_history`, all launch scripts | 0 |
| 3 | instance `-p 49620`, `/root/autodl-tmp` | 88 result JSONs, all logs, `run_1M.sh`, `run_matched.sh`, `.bash_history` | 0 |
| 4 | instance `-p 47335`, `/root/autodl-tmp` | full recursive grep | 1 — the string inside that instance's own stale `paper.tex` |

The commands used, so the audit is repeatable:

```bash
# 1. local
git log --oneline -S "0.025891"            # -> 5544c7b, which touched only paper.tex
grep -rn '0.025891' outputs/ docs/

# 2-4. each instance
grep -rn '0.025891' /root/autodl-tmp/ 2>/dev/null
grep -o -- '--hidden [0-9]*' /root/.bash_history | sort | uniq -c
grep -rn 'dist_h256\|dist_h128' /root/.bash_history
```

Two findings from the same sweep are recorded in §1 and §3.3: the recovered wall-clock per run,
and the fact that `dist_100.log` is not the log of `dist_100ep.json` despite the similar names.

#### Fix, and its verification

A replacement run was launched on the 4-GPU instance specifically so that the number can be
recorded rather than inferred:

```bash
torchrun --nproc_per_node=4 --standalone scripts/train_real_dist.py \
  --npz /root/autodl-tmp/camels_2M3.npz --grid-n 256 --k 12 \
  --hidden 128 --layers 3 --edge-chunk 250000 --use-checkpoint \
  --max-interactions None --epochs 100 --lr 1e-3 \
  --out /root/autodl-tmp/outputs/dist_h128_100ep.json
```

This is byte-identical to the `dist_h256` invocation except for `--hidden`. Its result JSON will
carry the `config` and `config_id` fields added in this commit, which is the check that the
recording fix actually works and not merely that it compiles.


### 3.2 Launch commands are not in `.bash_history`

The `dist_*` runs were started over non-interactive SSH, and non-interactive shells do not write
`.bash_history`. Recovered commands therefore exist only for the runs started interactively,
e.g.:

```
# outputs/tr_2M3_cos.json  (1 GPU, hidden=128, cap 2.5M, cosine)
PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=0 nohup python scripts/train_real.py \
  --npz /root/autodl-tmp/camels_2M3.npz --seed 0 --epochs 100 --grid-n 256 \
  --hidden 128 --layers 3 --edge-chunk 100000 --use-checkpoint \
  --max-interactions 2500000 --lr-schedule cosine \
  --out /root/autodl-tmp/outputs/tr_2M3_cos.json

# outputs/dist_6card_100ep.json  (6 GPU, hidden=128, full list)
nohup torchrun --nproc_per_node=6 --standalone scripts/train_real_dist.py \
  --npz /root/autodl-tmp/camels_2M3.npz --grid-n 256 --k 12 \
  --hidden 128 --layers 3 --edge-chunk 250000 --use-checkpoint \
  --max-interactions None --epochs 100 --lr 1e-3 \
  --out /root/autodl-tmp/outputs/dist_6card_100ep.json
```

The full recovered history is in `bash_history.txt`.

### 3.3 Deliberately mislabelled file

`dist_100.log` (world=6) does **not** correspond to `dist_100ep.json` (world=4). The names are
similar but they are different runs; `dist_100ep.json`'s log is `run_log.txt`. Verified by
comparing the per-epoch validation curves.

---

## 4. Search commands used

Reproduce the audit with:

```bash
# does a paper number exist in any artifact?
grep -rn '<value>' outputs/ docs/

# what config did a distributed run use?  (only works if the config was recorded,
# which is true only from the commit that added the `config` field onward)
python -c "import json,sys;print(json.load(open(sys.argv[1])).get('config'))" outputs/foo.json

# which run produced a given log?  compare curves, not names
grep '^epoch' <log> | head -5
```
