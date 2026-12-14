#!/usr/bin/env bash
# Score each finished A/B arm with the ensemble metrics, one arm per GPU.
#
# Uses last.pt, not best.pt: every arm runs the same fixed number of steps
# (6,280, chunk 0's full budget), so last.pt compares all four at the same
# point on the schedule. best.pt would pick a different step per arm and
# confound the comparison with early stopping.
#
# Each arm is read back through its own saved config, so the flow settings
# (scale_free_state_edge, noise_smoothing_rounds) match what it trained with --
# a mismatch there would sample from a different base distribution than the
# model was fitted to and silently produce nonsense.
#
#   scripts/eval_scale_free_ab.sh              # all four, GPUs 4,5,6,7
#   ARMS="a_raw0 c_sf0" GPUS=4,6 scripts/eval_scale_free_ab.sh
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="${RUN_PYTHON:-/home/ubuntu/miniforge3/envs/af3/bin/python}"
IFS=',' read -r -a GPU_LIST <<< "${GPUS:-4,5,6,7}"
read -r -a ARM_LIST <<< "${ARMS:-a_raw0 b_raw8 c_sf0 d_sf8}"
NUM_SAMPLES="${NUM_SAMPLES:-100}"
# The whole frozen holdout. It is 25 domains and cannot be more: the manifest
# fixes the train/val split, and growing it would take domains out of training
# and break comparability with every run recorded in the README. Five was the
# A/B's working number and is too few to separate a domain-specific failure
# (1sxjE02 at 450 K, README section 20) from a systematic one -- which is the
# question this default exists to answer. Costs ~5x the 5-domain run.
MAX_DOMAINS="${MAX_DOMAINS:-25}"

mkdir -p logs/ab_scale_free

pids=()
for index in "${!ARM_LIST[@]}"; do
  arm="${ARM_LIST[$index]}"
  gpu="${GPU_LIST[$(( index % ${#GPU_LIST[@]} ))]}"
  dir="checkpoints_ab_scale_free/${arm}"
  if [[ ! -f "${dir}/last.pt" ]]; then
    echo "skip ${arm}: ${dir}/last.pt not found" >&2
    continue
  fi
  echo "eval ${arm} -> GPU ${gpu}"
  CUDA_VISIBLE_DEVICES="${gpu}" nohup "${PYTHON}" scripts/evaluate_ensemble.py \
    --config "${dir}/config.yaml" \
    --checkpoint "${dir}/last.pt" \
    --num-samples "${NUM_SAMPLES}" \
    --max-domains "${MAX_DOMAINS}" \
    --device cuda:0 \
    > "logs/ab_scale_free/eval_${arm}.log" 2>&1 &
  pids+=($!)
done

status=0
for pid in "${pids[@]}"; do
  wait "${pid}" || status=1
done
echo "evaluations finished (status ${status}); logs: logs/ab_scale_free/eval_*.log"
exit "${status}"
