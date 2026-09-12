#!/usr/bin/env bash
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/Laniakea-HMMP
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for s in 0 1 2; do
  OUTJ=/root/autodl-tmp/outputs/baseline_1M_seed${s}.json
  if [ -f "$OUTJ" ]; then echo "seed $s already done, skipping"; continue; fi
  echo "=== 1M seed $s : $(date) ==="
  $PY scripts/benchmark_baselines.py --npz /root/autodl-tmp/camels_2M3.npz \
    --n 1000000 --epochs 100 --hidden 128 --layers 3 --grid-n 256 --seed $s \
    --models hmmp,graph_transformer,clustergcn,uvnet3d,graphsage \
    --edge-chunk 100000 --max-interactions 2500000 \
    --out "$OUTJ"
  echo "=== seed $s exit=$? ==="
done
echo "=== ALL_SEEDS_DONE $(date) ==="
