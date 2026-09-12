#!/usr/bin/env bash
# Is the sampled pipeline bit-deterministic on this machine? Measured, not assumed.
#
# Why this exists: we had been writing "reproduces bit-for-bit" about GPU re-runs of
# scripts/exact_nbody_sampled.py. The far field is accumulated with index_add_ on the GPU, whose
# reduction order is not fixed, so that claim is false in general. The measurement it should have
# been: repeated identical runs agree to ~1e-7 relative for the monopole (float32 round-off) and to
# ~0.4% for the quadrupole, the latter only because the error being measured is ~3x smaller -- the
# same field-level noise is simply a larger fraction of a smaller number. Both sit below the
# query-sampling spread (~1.2-1.7% at Q=2048), which is the uncertainty the paper quotes.
#
#   bash scripts/check_gpu_determinism.sh            # 3 runs each of p=0 and p=1 at 2.3M
set -u
REPO=${REPO:-/root/autodl-tmp/Laniakea-HMMP}
NPZ=${NPZ:-/root/autodl-tmp/camels_2M3.npz}
OUT=${OUT:-/root/autodl-tmp/outputs}
PY=${PY:-/root/miniconda3/bin/python}
RUNS=${RUNS:-3}
N=${N:-2300000}
Q=${Q:-2048}

cd "$REPO" || exit 1
export PYTHONPATH="$REPO/src"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

for quad in "" "--quadrupole"; do
  tag=$([ -n "$quad" ] && echo p1 || echo p0)
  echo "######## ${tag} : ${RUNS} identical runs ########"
  for i in $(seq 1 "$RUNS"); do
    $PY scripts/exact_nbody_sampled.py --npz "$NPZ" --n "$N" --n-query "$Q" --theta 0.5 \
        --seed 0 --query-seed 0 $quad --out "$OUT/determinism_${tag}_run${i}.json" \
        > "$OUT/determinism_${tag}_run${i}.log" 2>&1
    $PY - "$OUT/determinism_${tag}_run${i}.json" "$i" "$tag" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(f"  {sys.argv[3]} run {sys.argv[2]}: force {d['force']['mean_rel_err']!r} "
      f" tidal {d['tidal']['mean_rel_err']!r}")
PY
  done
done
echo "=== DETERMINISM_DONE $(date) ==="
