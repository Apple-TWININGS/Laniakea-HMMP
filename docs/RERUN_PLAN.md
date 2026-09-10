# Re-run plan (one GPU campaign)

Everything below produces **committed artifacts** so that every number in the paper is
traceable to a file in this repository.

> **Status (updated after the 2026-09-11 session).** The repository is not a git checkout on
> the A800 box, so `git pull` fails there — sync individual files (see "Syncing" at the end)
> or re-upload.
>
> **Already done:** memory curve to 2.3M (11.795 GB uncapped on one 80 GB GPU), cross-sim
> probe with `--dump-preds` (directly measured `r`), **100K baselines × 5 seeds and 500K
> baselines × 3 seeds** — the last of which produced the paper's strongest empirical result
> (HMMP significantly better than Graph Transformer and Cluster-GCN at 500K; the ordering
> crosses over between 100K and 500K).

| Tier | Jobs | Cost | Value |
|---|---|---|---|
| **Tier 1 — done** | memory to 2.3M; cross-sim `--dump-preds` | done | two provenance gaps closed |
| **Tier 2a — done** | 100K × 5 seeds, 500K × 3 seeds (5 methods) | done | **the crossover result** |
| **Tier 2b — NEXT** | **2.3M baselines** (below) | ~2 h (1 seed) / ~6 h (3 seeds), 1 GPU | the scale the main model uses |
| **Tier 3 — optional** | 5-seed 200-epoch physics vs pure | 12 h, 4 GPU | now a *properly paired* design after the seeding fix; can take `p≈0.15` to `p<0.05` |
| **Tier 4 — figure** | weighted-loss rerun (`--loss-type weighted`) to brighten the dark-matter peaks in the hero figure | ~3 h, 4 GPU | the over-smoothing visible in Fig. 1 |

Set up once:

```bash
cd /root/autodl-tmp/Laniakea-HMMP
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p /root/autodl-tmp/outputs
```

> **Before starting:** confirm the data paths used below exist on the box —
> `/root/autodl-tmp/camels_2M3.npz`, `/root/autodl-tmp/camels_1M.npz`, and the Astrid CMD
> grid. Adjust the flags if yours live elsewhere.

---

## Tier 2b — 2.3M baselines (the next job)

**Why.** The main model is trained at 2.3M, but the baselines so far stop at 500K. This is the
question a reviewer will ask. Two outcomes are both publishable:
- the graph baselines train and HMMP wins again → the crossover curve is complete;
- the graph baselines **OOM** on one 80 GB GPU → that *is* the scalability result, and we
  report the OOM rather than a number.

**Risk.** Extrapolating the memory curve (GraphSAGE/Cluster-GCN need 2.56 GB at 200K with
hidden${=}64$) suggests the graph baselines may exceed 80 GB when trained at 2.3M with
hidden${=}128$. The script catches a per-model failure and records `null`, so an OOM wastes
that model's slot but does not abort the run. `hmmp` is listed **first** so its number is
written to the log even if later models fail.

### Step 1 — one seed, feasibility (~2 h)

```bash
python scripts/benchmark_baselines.py --npz /root/autodl-tmp/camels_2M3.npz \
  --n 2300000 --epochs 100 --hidden 128 --layers 3 --grid-n 256 --seed 0 \
  --models hmmp,uvnet3d,graph_transformer,clustergcn,graphsage \
  --edge-chunk 250000 --max-interactions 2500000 \
  --out /root/autodl-tmp/outputs/baseline_2M3_seed0.json 2>&1 | tail -25
```

### Step 2 — remaining seeds (~4 h, overnight)

```bash
nohup bash -c 'for s in 1 2; do
  echo "=== 2.3M seed $s ==="
  python scripts/benchmark_baselines.py --npz /root/autodl-tmp/camels_2M3.npz \
    --n 2300000 --epochs 100 --hidden 128 --layers 3 --grid-n 256 --seed $s \
    --models hmmp,uvnet3d,graph_transformer,clustergcn,graphsage \
    --edge-chunk 250000 --max-interactions 2500000 \
    --out /root/autodl-tmp/outputs/baseline_2M3_seed${s}.json
done; echo DONE' > /root/autodl-tmp/2M3_loop.log 2>&1 & disown
```

### Step 3 — bring everything back

```bash
tar czf /root/autodl-tmp/2M3_artifacts.tgz -C /root/autodl-tmp \
  outputs/baseline_2M3_seed*.json
```

Pull it into `D:\my_projects\Laniakea-HMMP` and unpack into `outputs/`.

### Metric reminder

- `best_val_mse` — **held-out** validation MSE (10% of nodes). This is the comparison metric.
- `test_mse` — MSE over **all** nodes (90% train + 10% val). A fit-quality number, *not* a
  generalisation metric. It is recorded with `test_mse_definition` in the JSON for this reason.

---

## Tier 4 — brightening the hero figure

The hero figure's peaks are damped by the MSE objective (the over-smoothing we report). The
high-density-weighted loss counteracts it:

```bash
torchrun --nproc_per_node=4 --standalone scripts/train_real_dist.py \
  --npz /root/autodl-tmp/camels_2M3.npz --grid-n 256 --k 12 \
  --hidden 128 --layers 3 --epochs 200 --lr 1e-3 \
  --max-interactions None --edge-chunk 250000 --use-checkpoint \
  --use-transformer --transformer-layers 1 --seed 0 \
  --loss-type weighted \
  --plot-path /root/autodl-tmp/outputs/vis_slice_weighted.png \
  --save-model /root/autodl-tmp/outputs/phys_weighted.pt \
  --out /root/autodl-tmp/outputs/dist_phys_weighted.json
```

If the weighted run produces a visibly brighter peak field **without worsening the val MSE
materially**, it becomes the new Figure 1 and the over-smoothing paragraph is updated to say
the weighted objective mitigates (not removes) it.

---

## Tier 1 — already completed (kept for reference)

### Job 3 — memory curve up to 2.3M (1 GPU, minutes)

`--models hmmp` only, because the graph baselines would need the full edge set at 2.3M. This
keeps the same `--hidden 64` default as the existing 10K–200K measurements, so the new point
is directly comparable and simply extends the curve.

**Run it twice: uncapped first, then capped.** At 2.3M the uncapped interaction list has
~136M entries, and knowing whether it fits on one 80 GB GPU is itself a useful result.

```bash
# (a) uncapped
python scripts/benchmark_memory.py --npz /root/autodl-tmp/camels_2M3.npz \
  --scales 10000,50000,100000,200000,500000,1000000,2300000 \
  --models hmmp \
  --out /root/autodl-tmp/outputs/memory_hmmp_2M3_uncapped.json 2>&1 | tail -15

# (b) capped at 2.5M entries, exactly as the single-GPU training runs do
python scripts/benchmark_memory.py --npz /root/autodl-tmp/camels_2M3.npz \
  --scales 10000,50000,100000,200000,500000,1000000,2300000 \
  --models hmmp --max-interactions 2500000 \
  --out /root/autodl-tmp/outputs/memory_hmmp_2M3_capped.json 2>&1 | tail -15
```

The script catches an OOM per model and records `null`, so a failure is data, not a crash —
send me both JSONs either way.

### Job 4 — cross-simulator probe with `--dump-preds` (1 GPU, minutes)

Turns the **inferred** `r≈0.03` into a **directly measured** one and saves the arrays.

```bash
ls -la /root/autodl-tmp/data_cache/ | grep -i astrid   # confirm the grid filename first

python scripts/cross_scale_test.py --npz /root/autodl-tmp/camels_1M.npz \
  --grid /root/autodl-tmp/data_cache/Grids_Mtot_Nbody_Astrid_1P_128_z=0.0.npy \
  --box 100.0 --n 50000 --epochs 50 --domain-adapt \
  --dump-preds /root/autodl-tmp/outputs/cross_astrid_da_preds.npz \
  --out /root/autodl-tmp/outputs/cross_astrid_da_measured.json 2>&1 | tail -30

python scripts/cross_scale_test.py --npz /root/autodl-tmp/camels_1M.npz \
  --grid /root/autodl-tmp/data_cache/Grids_Mtot_Nbody_Astrid_1P_128_z=0.0.npy \
  --box 100.0 --n 100000 --epochs 50 --domain-adapt \
  --dump-preds /root/autodl-tmp/outputs/cross_astrid_da_100k_preds.npz \
  --out /root/autodl-tmp/outputs/cross_astrid_da_100k_measured.json 2>&1 | tail -30
```

Expect `pearson_r` near `0.03` and `-0.13` with
`verdict: "essentially no transfer (report as negative result)"`. **If `identity_valid` is
`false`, stop and tell me** — that means the prediction collapsed and the numbers mean
something different.

### Bring the Tier-1 artifacts back

```bash
tar czf /root/autodl-tmp/tier1_artifacts.tgz -C /root/autodl-tmp \
  outputs/memory_hmmp_2M3_uncapped.json \
  outputs/memory_hmmp_2M3_capped.json \
  outputs/cross_astrid_da_measured.json \
  outputs/cross_astrid_da_100k_measured.json \
  outputs/cross_astrid_da_preds.npz \
  outputs/cross_astrid_da_100k_preds.npz
ls -la /root/autodl-tmp/tier1_artifacts.tgz
```

Pull it into the local `D:\my_projects\Laniakea-HMMP` and unpack into `outputs/`.

---

## Tier 2 — 500K baselines at the matched protocol (Job 2, optional)

The existing `outputs/baseline_500k.json` is a **30-epoch** run in which nothing converged
(val and test disagree). This re-run uses the same 100-epoch protocol as the 100K table.

```bash
nohup bash -c 'for seed in 0 1 2; do
  CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_baselines.py \
    --npz /root/autodl-tmp/camels_2M3.npz --n 500000 \
    --epochs 100 --hidden 128 --layers 3 --grid-n 256 --seed $seed \
    --models hmmp,graph_transformer,clustergcn,graphsage \
    --out /root/autodl-tmp/outputs/baseline_500k_100ep_seed${seed}.json \
    > /root/autodl-tmp/baseline500k_seed${seed}.log 2>&1
done; echo ALL_DONE' > /root/autodl-tmp/baseline500k_loop.log 2>&1 & disown
```

---

## Tier 3 — extend both arms to 5 paired seeds (Job 1, optional)

**Why only 2 new seeds per arm.** Paired analysis on the existing three seeds gives `t=2.26`,
`df=2`, `p≈0.15` — a trend, not a result. With the measured paired effect size (`d≈1.31`),
`n=4` gives `t≈2.61` against a critical value of `3.182` (**still not significant**), whereas
`n=5` gives `t≈2.92` against `2.776`, i.e. `p<0.05`. Five paired seeds is therefore the
cheapest design that can settle the question.

**Why this is serial, not parallel.** All existing runs (`world_size=4`) used **all four
GPUs** — including the pure multipole arm. Running physics on 3 GPUs while pure takes the
fourth would change `world_size`, and therefore the data sharding and `all_reduce` ordering,
which makes the new seeds incomparable with the existing ones and breaks the pairing. On a
4-GPU box the four runs are therefore sequential: `4 × ~3 h ≈ **12 h**`.

**Run physics first** — it carries the P(k) measurement the paper needs.

```bash
# ---- Arm A: physics-injected, seeds 3 and 4 (~6 h) ----
nohup bash -c 'for seed in 3 4; do
  echo "=== physics seed $seed ==="
  torchrun --nproc_per_node=4 --standalone scripts/train_real_dist.py \
    --npz /root/autodl-tmp/camels_2M3.npz --grid-n 256 --k 12 \
    --hidden 128 --layers 3 --epochs 200 --lr 1e-3 \
    --max-interactions None --edge-chunk 250000 --use-checkpoint \
    --use-transformer --transformer-layers 1 --seed $seed \
    --save-model /root/autodl-tmp/outputs/phys_seed${seed}.pt \
    --out /root/autodl-tmp/outputs/dist_phys_pk_seed${seed}.json \
    > /root/autodl-tmp/phys_seed${seed}.log 2>&1
done; echo ARM_A_DONE' > /root/autodl-tmp/arm_a.log 2>&1 & disown
echo "arm A launched PID=$!"
```

Wait for `ARM_A_DONE` in `/root/autodl-tmp/arm_a.log`, then:

```bash
# ---- Arm B: pure multipole, seeds 3 and 4 (~6 h) ----
# Identical to arm A except that the physics injection (--use-transformer +
# --transformer-layers) is absent, so this is a clean matched ablation.
nohup bash -c 'for seed in 3 4; do
  echo "=== pure seed $seed ==="
  torchrun --nproc_per_node=4 --standalone scripts/train_real_dist.py \
    --npz /root/autodl-tmp/camels_2M3.npz --grid-n 256 --k 12 \
    --hidden 128 --layers 3 --epochs 200 --lr 1e-3 \
    --max-interactions None --edge-chunk 250000 --use-checkpoint \
    --seed $seed \
    --save-model /root/autodl-tmp/outputs/pure_seed${seed}.pt \
    --out /root/autodl-tmp/outputs/pure_200ep_seed${seed}.json \
    > /root/autodl-tmp/pure_seed${seed}.log 2>&1
done; echo ARM_B_DONE' > /root/autodl-tmp/arm_b.log 2>&1 & disown
echo "arm B launched PID=$!"
```

Then the paired test (`scripts/paired_significance.py` pairs by seed index and supports globs):

```bash
cp /root/autodl-tmp/outputs/dist_phys_pk_seed*.json outputs/
cp /root/autodl-tmp/outputs/pure_200ep_seed*.json  outputs/

python scripts/paired_significance.py \
  --physics "outputs/dist_phys_pk_seed*.json" \
  --pure    "outputs/hmmp_pure_200ep*.json" "outputs/pure_200ep_seed*.json"
```

**Reading the outcome.** If `p<0.05`, the ~3% gain becomes a significant result and I will
promote it in the abstract and Section 4.1. If it stays above 0.05, the paper keeps the
honest "consistent trend" framing. Both outcomes are already written for.

> **Known limitation of this plan.** Physics seeds 0 and 1 have **no P(k)** in their JSONs
> (an evaluation crash), so after this run the physics P(k) column will rest on
> **seeds 2, 3, 4 (n=3)** rather than five. That is far better than the current `0.25–0.28`
> from two loose terminal readings, and we will state the seed count next to the value.
> Getting P(k) for all five physics seeds would mean re-running seeds 0–2 as well (≈+9 h) —
> say the word if you want that instead.

---

## Job 2 — 500K baselines, 3 seeds (1 GPU, ~1.5–3 h)

The existing `outputs/baseline_500k.json` is a **30-epoch** run in which nothing converged
(val and test disagree). This re-run uses the same 100-epoch protocol as the 100K table.

```bash
nohup bash -c 'for seed in 0 1 2; do
  CUDA_VISIBLE_DEVICES=0 python scripts/benchmark_baselines.py \
    --npz /root/autodl-tmp/camels_2M3.npz --n 500000 \
    --epochs 100 --hidden 128 --layers 3 --grid-n 256 \
    --seed $seed \
    --models hmmp,graph_transformer,clustergcn,graphsage \
    --out /root/autodl-tmp/outputs/baseline_500k_100ep_seed${seed}.json \
    > /root/autodl-tmp/baseline500k_seed${seed}.log 2>&1
done; echo ALL_DONE' > /root/autodl-tmp/baseline500k_loop.log 2>&1 & disown

# aggregate to mean/std for the paper table
python - <<'EOF'
import json, glob, statistics as st
rows = {}
for f in sorted(glob.glob("/root/autodl-tmp/outputs/baseline_500k_100ep_seed*.json")):
    for r in json.load(open(f))["results"]:
        rows.setdefault(r["model"], []).append(
            (r["best_val_mse"], r.get("test_mse_at_best_val"), r.get("test_mse")))
for m, v in rows.items():
    for i, name in enumerate(("val", "test@bestval", "test_final")):
        xs = [x[i] for x in v if x[i] is not None]
        if xs:
            print(f"{m:18s} {name:12s} {st.mean(xs):.6f} +/- {st.stdev(xs):.6f} (n={len(xs)})")
EOF
```

---

## Job 3 — memory curve up to 2.3M (1 GPU, minutes)

`--models hmmp` only: at 2.3M the graph baselines would need the full edge set.

```bash
nohup python scripts/benchmark_memory.py --npz /root/autodl-tmp/camels_2M3.npz \
  --scales 10000,50000,100000,200000,500000,1000000,2300000 \
  --models hmmp \
  --out /root/autodl-tmp/outputs/memory_hmmp_2M3.json \
  > /root/autodl-tmp/mem_2M3.log 2>&1 & disown
```

---

## Job 4 — cross-simulator probe with `--dump-preds` (1 GPU, minutes)

Turns the **inferred** `r≈0.03` into a **directly measured** one and saves the arrays.

```bash
# confirm the grid path first
ls -la /root/autodl-tmp/data_cache/ | grep -i astrid

python scripts/cross_scale_test.py --npz /root/autodl-tmp/camels_1M.npz \
  --grid /root/autodl-tmp/data_cache/Grids_Mtot_Nbody_Astrid_1P_128_z=0.0.npy \
  --box 100.0 --n 50000 --epochs 50 --domain-adapt \
  --dump-preds /root/autodl-tmp/outputs/cross_astrid_da_preds.npz \
  --out /root/autodl-tmp/outputs/cross_astrid_da_measured.json 2>&1 | tail -30

python scripts/cross_scale_test.py --npz /root/autodl-tmp/camels_1M.npz \
  --grid /root/autodl-tmp/data_cache/Grids_Mtot_Nbody_Astrid_1P_128_z=0.0.npy \
  --box 100.0 --n 100000 --epochs 50 --domain-adapt \
  --dump-preds /root/autodl-tmp/outputs/cross_astrid_da_100k_preds.npz \
  --out /root/autodl-tmp/outputs/cross_astrid_da_100k_measured.json 2>&1 | tail -30
```

Expect the JSON to report `pearson_r` around `0.03` and `-0.13` respectively with
`verdict: "essentially no transfer (report as negative result)"`. **If `identity_valid` is
`false`, stop and tell me** — that means the prediction collapsed and the numbers mean
something different.

---

## Job 5 — bring the artifacts back

```bash
tar czf /root/autodl-tmp/rerun_artifacts.tgz \
  -C /root/autodl-tmp outputs/dist_phys_pk_seed*.json \
  outputs/phys_seed*.pt \
  outputs/baseline_500k_100ep_seed*.json \
  outputs/memory_hmmp_2M3.json \
  outputs/cross_astrid_da*measured.json \
  outputs/cross_astrid_da*_preds.npz
ls -la /root/autodl-tmp/rerun_artifacts.tgz
```

Then pull `rerun_artifacts.tgz` down to the local `D:\my_projects\Laniakea-HMMP` and unpack
into `outputs/`.

---

## What I will do with the results

1. **Significance.** Recompute the paired test across 5 seeds. If `p<0.05`, the ~3%
   physics-injection gain is promoted from "consistent trend" to a significant result, and
   the abstract/section 4.1 wording flips accordingly. If it stays `>0.05`, the paper keeps
   the trend framing — either way the number comes from the committed JSONs.
2. **P(k).** Fill in per-seed P(k) for the physics-injected configuration (currently only
   `0.25–0.28` from two loose measurements) and confirm or revise the reported
   "MSE down, P(k) up" trade-off.
3. **Table columns.** Replace the final-epoch `test` column in the 100K and 500K baseline
   tables with the protocol-matched `test_mse_at_best_val`.
4. **Headline numbers.** Update every MSE/P(k)/test value in `paper.tex`, `PAPER_v2.md` and
   `README.md` from the new JSONs, then re-tag the repository.
5. **Cross-simulator.** Replace the inferred `r` with the measured `r`, and cite the dumped
   `.npz` as the artifact behind it.

## Notes / gotchas

- Use `nohup ... & disown` (already in the commands above) — an SSH drop will otherwise kill
  the run.
- If `torchrun` exits with code 2 on launch, there are leftover processes:
  `pkill -f train_real_dist; pkill -f torchrun; sleep 5`, then relaunch.
- Keep `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"` for the 2.3M runs.
- **Always `cp /root/autodl-tmp/outputs/*.json` and `*.log` back before finishing a session.**
  Physics seed 2's JSON was lost this way once and had to be recovered by hand.

## Syncing code to the box (there is no git checkout there)

`/root/autodl-tmp/Laniakea-HMMP` has the files but **no `.git`**, so `git pull` fails with
`fatal: not a git repository`. Check which revision the box is running before assuming it is
current:

```bash
cd /root/autodl-tmp/Laniakea-HMMP
grep -c "test_mse_at_best_val" scripts/benchmark_baselines.py   # expect >= 1
grep -c "save-model"           scripts/train_real_dist.py       # expect 1
grep -c "dump-preds"           scripts/cross_scale_test.py      # expect 1
grep -c "max-interactions"     scripts/benchmark_baselines.py   # expect >= 1
```

If any of those is `0`, fetch just the changed files (adjust for a private repo by using a
token, or `scp` them from the local machine):

```bash
BASE=https://raw.githubusercontent.com/Apple-TWININGS/Laniakea-HMMP/main
for f in scripts/benchmark_baselines.py scripts/train_real_dist.py \
         scripts/cross_scale_test.py scripts/benchmark_memory.py \
         scripts/paired_significance.py; do
  curl -fsSL "$BASE/$f" -o "$f" || echo "FAILED $f"
done
mkdir -p src/laniakea_hmmp/evaluate
curl -fsSL "$BASE/src/laniakea_hmmp/evaluate/transfer.py" \
  -o src/laniakea_hmmp/evaluate/transfer.py
```

**Better long-term fix:** make that directory a real clone (`git init && git remote add
origin … && git fetch && git checkout -f main`) so `git pull` works from then on. Do this
before the next campaign — hand-syncing files is how a stale script silently produces
unreproducible numbers.

## Open items after the 2.3M run

1. Add the 2.3M point (and any OOM) to the baseline table; update the crossover statement.
2. If the graph baselines OOM at 2.3M, say so explicitly — that is the scalability result.
3. Re-run the reproducibility/consistency pass across `paper.tex`, `PAPER_v2.md`, `README.md`.
4. Re-tag the repository (the existing `v1.0-paper` tag is **stale** — it predates the
   seeding fix, the corrected Appendix B, the 500K results and the metric relabelling; do not
   cite it until it is re-cut).
