#!/usr/bin/env bash
PY=/root/miniconda3/bin/python
cd /root/autodl-tmp/Laniakea-HMMP
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=/root/autodl-tmp/outputs
# 500K and 1M also get a matched-configuration re-run: the GT baseline has no checkpoint
# either. (This comment was repaired 2026-09-13; the original was corrupted through a GBK
# console round-trip and part of it had become U+FFFD.)
for scale in 500000 1000000; do
  for s in 0 1 2; do
    OUTJ="$OUT/baseline_matched_${scale}_seed${s}.json"
    if [ -f "$OUTJ" ]; then echo "skip $OUTJ"; continue; fi
    echo "=== matched scale=$scale seed=$s : $(date) ==="
    $PY scripts/benchmark_baselines.py --npz /root/autodl-tmp/camels_2M3.npz \
      --n $scale --epochs 100 --hidden 128 --layers 3 --grid-n 256 --seed $s \
      --models hmmp,graph_transformer,clustergcn,uvnet3d,graphsage \
      --edge-chunk 100000 --max-interactions 2500000 --use-checkpoint \
      --out "$OUTJ"
  done
done
echo "=== MATCHED_DONE $(date) ==="
