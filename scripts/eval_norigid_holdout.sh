#!/usr/bin/env bash
# Score the norigid checkpoint over the *whole* frozen holdout, split by
# temperature across GPUs.
#
# Why all 25 domains: the 5-domain default cannot tell a domain-specific
# failure from a systematic one, and there is an open question of exactly that
# shape -- 1sxjE02 scores contact J 0.036 at 450 K against MD's 0.271 while the
# other 24 units sit at or above their baselines (README section 20). Five
# domains is also where the A/B was scored, so this is the number that should
# be quoted going forward. 25 is the ceiling: the manifest freezes the split.
#
# Why split by temperature rather than by domain: evaluate_ensemble.py has no
# domain offset, but it does take --temperatures, and per-temperature is how
# these metrics have to be read anyway -- contact Jaccard is strongly
# temperature-dependent and the MD baseline moves with it (0.765 at 320 K to
# 0.363 at 450 K), so a pooled number hides the thing being looked for.
#
#   scripts/eval_norigid_holdout.sh
#   CHECKPOINT=.../last.pt scripts/eval_norigid_holdout.sh
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

PYTHON="${RUN_PYTHON:-/home/ubuntu/miniforge3/envs/af3/bin/python}"
CONFIG="${CONFIG:-configs/mdcath_backbone_rotate_displacement_norigid.yaml}"
CHECKPOINT="${CHECKPOINT:-checkpoints_mdcath_displacement_norigid/best.pt}"
NUM_SAMPLES="${NUM_SAMPLES:-100}"
MAX_DOMAINS="${MAX_DOMAINS:-25}"
OUT_DIR="${OUT_DIR:-logs/norigid_holdout}"

# 450 K gets its own card: it is the condition the outlier sits at and the one
# where the headroom against the MD baseline is already gone, so it is the
# answer worth having first. The two cheapest temperatures share a card.
declare -a SPLITS=("450" "320,348" "379" "413")
declare -a GPUS_FOR_SPLIT=(4 5 6 7)

mkdir -p "${OUT_DIR}"

if [[ ! -f "${CHECKPOINT}" ]]; then
  echo "error: checkpoint not found: ${CHECKPOINT}" >&2
  exit 1
fi

pids=()
names=()
for index in "${!SPLITS[@]}"; do
  temperatures="${SPLITS[$index]}"
  gpu="${GPUS_FOR_SPLIT[$index]}"
  name="${temperatures//,/_}"
  echo "eval T=${temperatures} K -> GPU ${gpu}  (${OUT_DIR}/T${name}.log)"
  CUDA_VISIBLE_DEVICES="${gpu}" nohup "${PYTHON}" scripts/evaluate_ensemble.py \
    --config "${CONFIG}" \
    --checkpoint "${CHECKPOINT}" \
    --num-samples "${NUM_SAMPLES}" \
    --max-domains "${MAX_DOMAINS}" \
    --temperatures "${temperatures}" \
    --device cuda:0 \
    > "${OUT_DIR}/T${name}.log" 2>&1 &
  pids+=($!)
  names+=("${temperatures}")
done

status=0
for index in "${!pids[@]}"; do
  if ! wait "${pids[$index]}"; then
    echo "T=${names[$index]} FAILED (see ${OUT_DIR}/)" >&2
    status=1
  fi
done
echo "holdout evaluation finished (status ${status}); logs: ${OUT_DIR}/"
exit "${status}"
