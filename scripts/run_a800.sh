#!/usr/bin/env bash
# A800 one-shot: train HMMP on the full / subsampled CAMELS snapshot.
# Assumes snapshot_014.hdf5 is at /root/autodl-tmp/snapshot_014.hdf5 and the repo
# is at /root/autodl-tmp/Laniakea-HMMP.
set -e

SNAP=${SNAP:-/root/autodl-tmp/snapshot_014.hdf5}
MAXP=${MAXP:-2300000}          # 2300000 (paper main) or 16777216 (full)
GRIDN=${GRIDN:-256}
K=${K:-12}
HIDDEN=${HIDDEN:-64}
LAYERS=${LAYERS:-3}
EPOCHS=${EPOCHS:-2}            # start with a 2-epoch acceptance test
QUERY_BATCH=${QUERY_BATCH:-500000}
EDGE_CHUNK=${EDGE_CHUNK:-2000000}
OUT=${OUT:-/root/autodl-tmp/outputs/real_2M3.json}

mkdir -p /root/autodl-tmp/outputs
cd /root/autodl-tmp/Laniakea-HMMP

echo "=== HMMP on REAL CAMELS ==="
echo "max_particles=${MAXP}  grid_n=${GRIDN}  k=${K}  hidden=${HIDDEN}  layers=${LAYERS}"
echo "epochs=${EPOCHS}  edge_chunk=${EDGE_CHUNK}  query_batch=${QUERY_BATCH}"
echo "snapshot=${SNAP}"
echo "out=${OUT}"
echo ""

# NOTE: run in background via nohup so SSH disconnects don't kill it.
nohup python scripts/train_real.py \
  --snapshot "${SNAP}" \
  --max-particles ${MAXP} \
  --grid-n ${GRIDN} \
  --k ${K} \
  --query-batch ${QUERY_BATCH} \
  --hidden ${HIDDEN} --layers ${LAYERS} \
  --edge-chunk ${EDGE_CHUNK} \
  --epochs ${EPOCHS} --lr 1e-3 \
  --out "${OUT}" \
  > /root/autodl-tmp/run_log.txt 2>&1 &
PID=$!
echo "started PID=${PID}"
echo "log: tail -f /root/autodl-tmp/run_log.txt"
echo "result: ${OUT}"
echo "$PID" > /root/autodl-tmp/run_pid.txt
