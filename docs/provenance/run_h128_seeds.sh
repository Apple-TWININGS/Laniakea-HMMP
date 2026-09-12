#!/usr/bin/env bash
# Full-capacity (hidden=128, layers=3) 2.3M HMMP runs, seeds 1 and 2.
# Seed 0 was produced by the identical configuration into dist_h128_100ep.json,
# so this script completes a 3-seed full-capacity mean +- std at 2.3M.
set -u
PY=/root/miniconda3/bin/python
TR=/root/miniconda3/bin/torchrun
REPO=/root/autodl-tmp/Laniakea-HMMP
cd "$REPO"
# The package lives under src/ and is not installed into the conda env on this
# box, so the src directory must be on PYTHONPATH for `import laniakea_hmmp`.
export PYTHONPATH="$REPO/src"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

PYTHONPATH="$REPO/src" $PY -c "import laniakea_hmmp" || { echo "FATAL: laniakea_hmmp not importable"; exit 1; }

for s in 1 2; do
  OUTJ=/root/autodl-tmp/outputs/dist_h128_100ep_seed${s}.json
  if [ -f "$OUTJ" ]; then echo "skip $OUTJ"; continue; fi
  echo "=== h128 full-capacity seed $s : $(date) ==="
  $TR --nproc_per_node=4 scripts/train_real_dist.py \
    --npz /root/autodl-tmp/camels_2M3.npz --max-particles 2300000 \
    --epochs 100 --hidden 128 --layers 3 --seed $s --k 12 \
    --edge-chunk 250000 --use-checkpoint --loss-type mse \
    --out "$OUTJ" > /root/autodl-tmp/dist_h128_seed${s}.log 2>&1
  echo "=== seed $s exit=$? : $(date) ==="
done
echo "=== H128_SEEDS_DONE $(date) ==="
