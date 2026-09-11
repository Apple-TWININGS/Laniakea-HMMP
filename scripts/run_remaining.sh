#!/usr/bin/env bash
# One-shot unattended campaign runner.
#
# Usage (on the GPU box, from the repository root):
#     bash scripts/run_remaining.sh 2>&1 | tee -a /root/autodl-tmp/campaign.log
#
# It is safe to re-run: every step checks whether its output already exists and skips it.
# Nothing here overwrites an existing result file unless you delete it first.
#
# What it does and why:
#   0. Verifies the synced scripts actually contain the features the runs need. Fails fast
#      with a readable message instead of dying halfway through a 2-hour job.
#   1. Clears leftover GPU processes (earlier crashed runs have left 78 GB allocated).
#   2. Runs the 1M baseline comparison, seed by seed.
#   3. Packages every JSON/PNG/log produced into one tarball to pull back.
#
# The 2.3M *training* jobs are deliberately NOT here: a single 80 GB card cannot hold the
# 2.3M forward+backward (measured: OOM at 78.6 GB even with the interaction list capped and
# no transformer), so 2.3M needs the 4-card distributed script.

set -u

ROOT="${ROOT:-/root/autodl-tmp}"
REPO="${REPO:-$ROOT/Laniakea-HMMP}"
NPZ="${NPZ:-$ROOT/camels_2M3.npz}"
OUT="$ROOT/outputs"
mkdir -p "$OUT"

cd "$REPO" || { echo "FATAL: $REPO not found"; exit 1; }
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

say() { echo; echo "=== $* ==="; }

# --------------------------------------------------------------------------------------
say "Step 0: prerequisite check"
# --------------------------------------------------------------------------------------
fail=0
check() {  # check <file> <pattern> <description>
  if [ ! -f "$1" ]; then echo "  MISSING FILE : $1"; fail=1; return; fi
  n=$(grep -c "$2" "$1" 2>/dev/null || echo 0)
  if [ "$n" -ge 1 ]; then
    echo "  ok  ($n)  $3"
  else
    echo "  STALE      $3   [need pattern '$2' in $1]"; fail=1
  fi
}
check scripts/benchmark_baselines.py "failed.append"                    "per-model error isolation"
check scripts/benchmark_baselines.py "edge_chunk=kw.get"                "edge_chunk forwarded to baselines"
check scripts/benchmark_baselines.py "test_mse_at_best_val"             "protocol-matched test metric"
check scripts/train_real.py         "loss-type"                         "weighted loss available"
check scripts/train_real.py         "plot-path"                          "figure output available"
check src/laniakea_hmmp/train/trainer.py "density_weighted"             "TrainConfig.density_weighted"
check src/laniakea_hmmp/models/baselines.py "edge_chunk: int | None = 500000" "GraphTransformer accepts edge_chunk"

if [ "$fail" -ne 0 ]; then
  cat <<'EOF'

  ---------------------------------------------------------------
  Some files on this box are OUT OF DATE. Sync them first:

  BASE=https://raw.githubusercontent.com/Apple-TWININGS/Laniakea-HMMP/main
  for f in scripts/benchmark_baselines.py scripts/train_real.py \
           src/laniakea_hmmp/models/baselines.py \
           src/laniakea_hmmp/train/trainer.py \
           src/laniakea_hmmp/evaluate/transfer.py ; do
    curl -fsSL "$BASE/$f" -o "$f" && echo "OK   $f" || echo "FAIL $f"
  done
  ---------------------------------------------------------------
EOF
  exit 1
fi

# --------------------------------------------------------------------------------------
say "Step 1: clear leftover GPU processes"
# --------------------------------------------------------------------------------------
pkill -f benchmark_baselines.py 2>/dev/null && echo "  killed stale benchmark_baselines.py"
pkill -f train_real.py          2>/dev/null && echo "  killed stale train_real.py"
pkill -f train_real_dist.py     2>/dev/null && echo "  killed stale train_real_dist.py"
sleep 8
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
fi

# --------------------------------------------------------------------------------------
say "Step 2: 1M baseline comparison (5 methods x 3 seeds)"
# --------------------------------------------------------------------------------------
# --edge-chunk 100000 is now genuinely forwarded to the baselines' attention, so the graph
# baselines get the same memory control HMMP has. Without that, an OOM here would have
# looked like a scalability win for HMMP when it was really an unfair configuration.
for s in 0 1 2; do
  OUTJ="$OUT/baseline_1M_seed${s}.json"
  if [ -f "$OUTJ" ]; then echo "  seed $s already done, skipping"; continue; fi
  echo "--- 1M seed $s ---"
  python scripts/benchmark_baselines.py --npz "$NPZ" \
    --n 1000000 --epochs 100 --hidden 128 --layers 3 --grid-n 256 --seed "$s" \
    --models hmmp,graph_transformer,clustergcn,uvnet3d,graphsage \
    --edge-chunk 100000 --max-interactions 2500000 \
    --out "$OUTJ" 2>&1 | tail -20
done

# --------------------------------------------------------------------------------------
say "Step 3: package artifacts"
# --------------------------------------------------------------------------------------
TAR="$ROOT/campaign_artifacts.tgz"
tar czf "$TAR" -C "$ROOT" \
  $(cd "$ROOT" && ls outputs/baseline_1M_seed*.json 2>/dev/null) \
  $(cd "$ROOT" && ls outputs/probe_*.json 2>/dev/null) \
  2>/dev/null || true
echo "wrote $TAR"
ls -la "$TAR" 2>/dev/null || echo "  (nothing to package yet)"

say "DONE"
cat <<EOF

Pull the results back to the local machine:
    scp -P <port> root@<host>:$TAR .

Then tell the agent — it will fold the 1M point into the scale curve (100K -> 500K -> 1M).

Reminder: copy EVERY outputs/*.json back, not just the ones listed above. A physics seed
was lost that way once and had to be re-run.
EOF
