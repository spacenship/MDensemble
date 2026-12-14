#!/usr/bin/env bash
# Launch the four scale-free / smoothing arms, one per GPU.
#
# The arms are independent, so one GPU each finishes all four in the time one
# of them takes. Deliberately NOT torchrun across the four cards: that would
# serialise the arms and change the effective batch from 32 to 128, making the
# comparison against every previously recorded run a different experiment.
#
#   scripts/run_scale_free_ab.sh            # GPUs 4,5,6,7
#   GPUS=4,5 scripts/run_scale_free_ab.sh   # two arms at a time
#
# Chunk 0 must already be resident (scripts/prefetch_chunk.py); otherwise all
# four arms race on the same 138 GB download.
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="${RUN_PYTHON:-/home/ubuntu/miniforge3/envs/af3/bin/python}"
IFS=',' read -r -a GPU_LIST <<< "${GPUS:-4,5,6,7}"
ARMS=(a_raw0 b_raw8 c_sf0 d_sf8)

mkdir -p logs/ab_scale_free

if [[ ${#GPU_LIST[@]} -lt ${#ARMS[@]} ]]; then
  echo "warning: ${#GPU_LIST[@]} GPU(s) for ${#ARMS[@]} arms -- arms will share cards" >&2
fi

pids=()
for index in "${!ARMS[@]}"; do
  arm="${ARMS[$index]}"
  gpu="${GPU_LIST[$(( index % ${#GPU_LIST[@]} ))]}"
  config="configs/ablations/scale_free_ab_${arm}.yaml"
  log="logs/ab_scale_free/${arm}.log"
  echo "arm ${arm} -> GPU ${gpu}  (${config})"
  CUDA_VISIBLE_DEVICES="${gpu}" nohup "${PYTHON}" train.py --config "${config}" > "${log}" 2>&1 &
  pids+=($!)
done

echo
echo "launched ${#pids[@]} arm(s): ${pids[*]}"
echo "logs: logs/ab_scale_free/"

status=0
for index in "${!pids[@]}"; do
  if ! wait "${pids[$index]}"; then
    echo "arm ${ARMS[$index]} FAILED (see logs/ab_scale_free/${ARMS[$index]}.log)" >&2
    status=1
  else
    echo "arm ${ARMS[$index]} finished"
  fi
done
exit "${status}"
