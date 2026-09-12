#!/usr/bin/env bash
# Re-run the section 1a sampled exact-N-body validation with the CORRECTED tidal tensor
# (docs/PROVENANCE.md 3.4 / HANDOFF 2 R5). The old artifacts are left untouched: this writes
# to new names so the before/after pair survives.
#
# For every (N, Q) of the published table it produces two artifacts:
#   exact_sampled_fixed_*       monopole far field   -- comparable with the published numbers
#   exact_sampled_fixed_quad_*  complete p=1 operator -- monopole + quadrupole, force AND tidal
#
# Run on the GPU box:  bash scripts/rerun_sampled_validation.sh
set -u
REPO=/root/autodl-tmp/Laniakea-HMMP
cd "$REPO" || exit 1
export PYTHONPATH="$REPO/src"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
OUT=/root/autodl-tmp/outputs

for spec in "10000 512" "100000 2048" "1000000 2048" "2300000 1024" "2300000 2048"; do
  set -- $spec; N=$1; Q=$2
  for mode in fixed fixed_quad; do
    J="$OUT/exact_sampled_${mode}_n${N}_q${Q}.json"
    if [ -f "$J" ]; then echo "skip $J"; continue; fi
    QUAD=""
    [ "$mode" = "fixed_quad" ] && QUAD="--quadrupole"
    echo "=== N=$N Q=$Q mode=$mode : $(date) ==="
    /root/miniconda3/bin/python scripts/exact_nbody_sampled.py \
      --npz /root/autodl-tmp/camels_2M3.npz --n $N --n-query $Q --theta 0.5 \
      $QUAD --out "$J" > "$OUT/exact_sampled_${mode}_n${N}_q${Q}.log" 2>&1
    echo "exit=$? : $(date)"
  done
done
echo "=== SAMPLED_FIXED_DONE $(date) ==="
