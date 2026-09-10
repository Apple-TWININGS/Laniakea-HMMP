# Re-run plan (one GPU campaign)

Everything below produces **committed artifacts** so that every number in the paper is
traceable to a file in this repository. Run it top to bottom; each block is independent
except where noted.

Set up once:

```bash
cd /root/autodl-tmp/Laniakea-HMMP
git pull                      # must include fe71cc4 / 4bf3603 (save-model, dump-preds, test-mse)
git log --oneline -1
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p /root/autodl-tmp/outputs
```

> **Before starting:** confirm the two data paths used below actually exist on the box —
> `/root/autodl-tmp/camels_2M3.npz` (2.3M-particle training snapshot) and
> `/root/autodl-tmp/camels_1M.npz` (1M snapshot, source for the cross-simulator probe).
> Adjust `--npz` if yours live elsewhere.

---

## Job 0 — inventory first (30 seconds; this decides whether Job 1 costs 12 h or 15 h)

The paired test needs the **same seed set in both arms**. We currently hold:

| arm | committed locally | missing |
|---|---|---|
| physics-injected @200 ep | seed 0 (`0.022372`), seed 1 (`0.023005`) | **seed 2 (`0.022462`)** |
| pure multipole @200 ep | seed 0 (`0.023769`), seed 1 (`0.023421`), seed 2 (`0.022874`) | seeds 3, 4 |

Physics seed 2's value was printed to the terminal during the original campaign but its JSON
was **never pulled into the repository**. It may still be sitting on the box:

```bash
# run this on the A800 machine
ls -la /root/autodl-tmp/outputs/dist_phys_pk_seed*.json
cat /root/autodl-tmp/outputs/dist_phys_pk_seed2.json 2>/dev/null | head -20
```

- **If `dist_phys_pk_seed2.json` is there** → copy it down, and Job 1 only needs physics
  seeds **3, 4** and pure seeds **3, 4**: `4 runs × ~3 h ≈ **12 h**`.
- **If it is gone** → Job 1 must also re-run physics seed **2**: `5 runs × ~3 h ≈ **15 h**`.

Either way, **copy every `outputs/*.json` and `*.log` from the box into the local
`outputs/` before starting** — that is how we lost seed 2 in the first place.

---

## Job 1 — extend both arms to **5 paired seeds** (4 × A800, 12–15 h)

**Why only 2 (or 3) new seeds per arm.** We already hold paired 200-epoch runs for
seeds 0–2:

| seed | physics-injected | pure multipole | paired difference |
|---|---|---|---|
| 0 | 0.022372 | 0.023769 | 0.001397 |
| 1 | 0.023005 | 0.023421 | 0.000416 |
| 2 | 0.022462 | 0.022874 | 0.000412 |

Paired analysis on those three gives `t=2.26`, `df=2`, `p≈0.15` — a trend, not a result.
With the measured paired effect size (`d≈1.31`), `n=5` reaches `t≈2.92` against a critical
value of `2.776`, i.e. `p<0.05`. Note that `n=4` is **not** enough (`t≈2.61` against
`3.182`), which is exactly why the missing seed 2 matters.

**Why this is serial, not parallel.** All existing runs (`world_size=4`) used **all four
GPUs** — including the pure multipole arm. Running physics on 3 GPUs while pure takes the
fourth would change `world_size`, and therefore the data sharding and `all_reduce` ordering,
which makes the new seeds incomparable with the existing ones and breaks the pairing.

**Run physics first** — it carries the P(k) measurement the paper needs.

```bash
# ---- Arm A: physics-injected (seeds 3 4, plus 2 if Job 0 showed its JSON is gone) ----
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
# ---- Arm B: pure multipole, seeds 3 and 4 ----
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

Then the paired test (`scripts/paired_significance.py` supports globs and pairs by seed):

```bash
# bring the new JSONs next to the old ones first
cp /root/autodl-tmp/outputs/dist_phys_pk_seed*.json outputs/
cp /root/autodl-tmp/outputs/pure_200ep_seed*.json  outputs/

python scripts/paired_significance.py \
  --physics "outputs/dist_phys_pk_seed*.json" \
  --pure    "outputs/hmmp_pure_200ep*.json" "outputs/pure_200ep_seed*.json"
```

It prints the per-seed table, the mean/sd difference, Cohen's `d`, the paired `t`, the
`p<0.05` critical value for that `df`, a verdict, and a sign test.

**Reading the outcome.** If `p<0.05`, the ~3% gain becomes a significant result and I will
promote it in the abstract and Section 4.1. If it stays above 0.05, the paper keeps the
honest "consistent trend" framing. Both outcomes are already written for.

> **Known limitation of this plan.** Physics seeds 0 and 1 have **no P(k)** in their JSONs
> (an evaluation crash), so the P(k) column for the physics-injected arm will rest on the
> seeds that do have it rather than all five. That is still far better than the current
> `0.25–0.28` from two loose terminal readings, and we will state the seed count next to the
> value. Getting P(k) for all five physics seeds would mean re-running seeds 0–2 as well
> (≈+9 h) — say the word if you want that instead.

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
