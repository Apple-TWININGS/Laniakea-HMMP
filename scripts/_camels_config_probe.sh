#!/usr/bin/env bash
# Probe: does the CAMELS force ratio*theta curve depend on the tree configuration
# (leaf size / root-cell padding) rather than on the data?
set -u
REPO=/root/autodl-tmp/Laniakea-HMMP
cd "$REPO" || exit 1
export PYTHONPATH="$REPO/src"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=/root/miniconda3/bin/python
OUT=/root/autodl-tmp/outputs

run () {  # leaf pad tag
  echo "######## max_leaf=$1 size_pad=$2 tag=$3 ########"
  $P scripts/sweep_multipole_order_tidal_camels.py \
     --npz /root/autodl-tmp/camels_2M3.npz --n 100000 --n-query 2048 \
     --max-leaf "$1" --size-pad "$2" \
     --out "$OUT/order_sweep_tidal_camels_n100000_$3.json" 2>&1 | tail -14
}

run 8 1.05 leaf8
run 16 1.05 leaf16pad
run 8 1.0 leaf8pad1
echo "=== CFG_PROBE_DONE ==="
