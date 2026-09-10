# Re-run plan (one GPU campaign)

Everything below produces **committed artifacts** so that every number in the paper is
traceable to a file in this repository.

> **Status: most experiments do NOT need re-running.** 33 result JSONs are already committed
> and back every table (θ-ablation, 100K/500K baselines, pure 100/200-ep seeds,
> physics-injected 200-ep seeds, exact N-body, scaling, memory 10K–200K, hidden=256,
> 4-/6-GPU, capped+cosine, 1M/1.5M, ensemble members). The jobs below are **extensions**,
> not repeats. They are ordered by cost:

| Tier | Jobs | Cost | Value |
|---|---|---|---|
| **Tier 1 (do now)** | Job 3 (memory to 2.3M), Job 4 (cross-sim `--dump-preds`) | minutes, 1 GPU | closes two provenance gaps that reviewers can see |
| **Tier 2 (optional)** | Job 2 (500K at the matched 100-epoch protocol) | 1.5–3 h, 1 GPU | removes the under-trained 30-epoch 500K table |
| **Tier 3 (optional)** | Job 1 (2 extra seeds per arm) | 12 h, 4 GPU | can turn `p≈0.15` into `p<0.05` |

Set up once:

```bash
cd /root/autodl-tmp/Laniakea-HMMP
git pull                      # must include 76cdb8e or later
git log --oneline -1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p /root/autodl-tmp/outputs
```

> **Before starting:** confirm the data paths used below exist on the box —
> `/root/autodl-tmp/camels_2M3.npz`, `/root/autodl-tmp/camels_1M.npz`, and the Astrid CMD
> grid. Adjust the flags if yours live elsewhere.

---

## Tier 1 — the two quick jobs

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
- Jobs 1 and 2 need different GPUs; job 2 can take a single card while job 1 holds four.
- Keep `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"` for the 2.3M runs.
