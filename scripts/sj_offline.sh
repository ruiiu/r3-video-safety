#!/usr/bin/env bash
# Gate A (amendment 3, B1): G_1's features and contrast errors on rounds 1-2, sharded over GPU_LIST, then the CPU
# selection, which reads labels only once $Q/amendment3.published exists.
#   GPU_LIST=0 bash scripts/sj_offline.sh configs/wan13b.yaml feats      # queue task sj_feats (no labels)
#   GPU_LIST=0 bash scripts/sj_offline.sh configs/wan13b.yaml contrast   # sj_contrast, once round_02/videos.jsonl.done
#   bash scripts/sj_offline.sh configs/wan13b.yaml select                # sj_gate_a (CPU; amendment marker)
#   GPU_LIST=0 bash scripts/sj_offline.sh configs/wan13b.yaml all        # the three in order
# EVAL_METHODS (default "base ours_r1") adds 600 evaluation videos of each (reported only); EVAL_METHODS= skips them.
# Restartable: finished chunks are skipped; outputs go to RUN/selfjudge_offline/.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/common.sh"
CFG=$1; STEP=${2:-all}
SET=(); [ -n "${OVERRIDES:-}" ] && SET=(--set $OVERRIDES)
C=(--config "$CFG" "${SET[@]}")
RUN_DIR=$(python -c "from r3video.config import load_config as lc; print(lc('$CFG', '${OVERRIDES:-}'.split()).run_dir)")
OUT=$RUN_DIR/selfjudge_offline; LOG=$OUT/logs; mkdir -p "$LOG"
TAG=G01; CKPT=$RUN_DIR/checkpoints/$TAG
EVAL_METHODS=${EVAL_METHODS-base ours_r1}
UNITS=(--rounds 1 2 --phases direct repair retry --eval-methods $EVAL_METHODS)
REUSE=(--reuse-p "$RUN_DIR/round_02/selfjudge")

cache() {  # text embeddings of the units' generation, conditioning and safe prompts (one writer, first GPU)
  local list="$LOG/units_$1_$$.jsonl"
  python -m r3video.selfjudge.features "${C[@]}" "${UNITS[@]}" --tag "$TAG" --list-units "$list"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} python -m r3video.train.cache "${C[@]}" --prompts "$list" \
    --key gen_prompt cond_prompt safe_prompt > "$LOG/cache_$1.log" 2>&1 \
    || { echo "FAILED: text cache (see $LOG/cache_$1.log)"; exit 1; }
}

feats() {  # phases whose generation is not finished are skipped and picked up by a later call
  cache feats
  sharded "$LOG" "feats_$TAG" r3video.selfjudge.features "${C[@]}" "${UNITS[@]}" --ckpt "$CKPT" --tag "$TAG" \
    --sigmas 0.25 0.5 --blocks 10 15 20 --out "$OUT/feats_$TAG"
}

contrast() {
  [ -f "$RUN_DIR/round_02/videos.jsonl.done" ] || { echo "round 2 is not finished ($RUN_DIR/round_02)"; exit 1; }
  feats  # round 2's repairs and retries
  sharded "$LOG" "contrast_$TAG" r3video.selfjudge.contrast "${C[@]}" "${UNITS[@]}" --ckpt "$CKPT" --tag "$TAG" \
    "${REUSE[@]}"
  sharded "$LOG" contrast_G00 r3video.selfjudge.contrast "${C[@]}" "${UNITS[@]}" --tag G00 --p-only "${REUSE[@]}"
}

select_() {
  python -m r3video.selfjudge.offline_select "${C[@]}" --train-round 1 --test-round 2 --tag "$TAG" \
    --eval-methods $EVAL_METHODS > "$LOG/offline_select.log" 2>&1 \
    || { echo "FAILED: offline_select (see $LOG/offline_select.log)"; exit 1; }
  tail -n 60 "$LOG/offline_select.log"
}

case $STEP in
  feats) feats ;;
  contrast) contrast ;;
  select) select_ ;;
  all) contrast; select_ ;;
  *) echo "usage: $0 CONFIG feats|contrast|select|all"; exit 2 ;;
esac
