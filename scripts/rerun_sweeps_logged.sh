#!/usr/bin/env bash
# Re-run every sweep with a tee'd log, so the box (and the repo) carry a complete
# stdout record next to each artifact. Deterministic seeds: the JSONs must come out
# identical to the earlier un-logged runs, which is itself a check.
set -u
REPO=/root/autodl-tmp/Laniakea-HMMP
cd "$REPO" || exit 1
export PYTHONPATH="$REPO/src"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=/root/miniconda3/bin/python
OUT=/root/autodl-tmp/outputs
NPZ=/root/autodl-tmp/camels_2M3.npz

sweep () {  # tag extra-args...
  tag=$1; shift
  echo "######## $tag ########"
  $P scripts/sweep_multipole_order_tidal_camels.py "$@" \
     --out "$OUT/$tag.json" 2>&1 | tee "$OUT/$tag.log" | tail -4
}

sweep order_sweep_tidal_camels_n100000_leaf8       --npz $NPZ --n 100000  --n-query 2048 --max-leaf 8  --size-pad 1.05
sweep order_sweep_tidal_camels_n100000_leaf16pad   --npz $NPZ --n 100000  --n-query 2048 --max-leaf 16 --size-pad 1.05
sweep order_sweep_tidal_camels_n100000_leaf8pad1   --npz $NPZ --n 100000  --n-query 2048 --max-leaf 8  --size-pad 1.0
sweep order_sweep_tidal_camels_n1000000_q2048_leaf8 --npz $NPZ --n 1000000 --n-query 2048 --max-leaf 8 --size-pad 1.05
sweep order_sweep_tidal_camels_n2300000_q2048_leaf8 --npz $NPZ --n 2300000 --n-query 2048 --max-leaf 8 --size-pad 1.05
sweep order_sweep_tidal_synth100k_leaf8            --npz /root/autodl-tmp/_synth_100k.npz        --n 100000 --n-query 2048 --max-leaf 8 --size-pad 1.05
sweep order_sweep_tidal_synth100k_eqm_leaf8        --npz /root/autodl-tmp/_synth_100k_eqmass.npz --n 100000 --n-query 2048 --max-leaf 8 --size-pad 1.05

echo "######## agg_vs_percell camels ########"
$P scripts/diagnose_aggregate_vs_percell.py --npz $NPZ --n 100000 --n-query 512 \
   --out "$OUT/agg_vs_percell_camels_n100000.json" 2>&1 | tee "$OUT/agg_vs_percell_camels_n100000.log" | tail -4

echo "=== LOGGED_RERUN_DONE $(date) ==="
