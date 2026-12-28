#!/usr/bin/env bash
# Gate B (amendment 3, B2): the Gate A winner's frozen recipe on round R with judge G_{R-1}.
#   GPU_LIST=0 bash scripts/sj_shadow.sh configs/wan13b.yaml 3    # reported
#   GPU_LIST=0 bash scripts/sj_shadow.sh configs/wan13b.yaml 4    # decides: $Q/sj_go.ok or $Q/sj_nogo
# Only the winner's inputs are computed with G_{R-1}: PR its sigma and block on rounds 1..R; PC those plus p and
# p_safe errors on rounds 1..R; CT p and p_safe errors on rounds R-1, R; LR p errors of G_{R-1} and G_0 on rounds
# R-1, R. After a Gate A NO-GO no GPU work runs (the deciding round writes sj_nogo). Restartable.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/common.sh"
CFG=$1; R=$2
SET=(); [ -n "${OVERRIDES:-}" ] && SET=(--set $OVERRIDES)
C=(--config "$CFG" "${SET[@]}")
RUN_DIR=$(python -c "from r3video.config import load_config as lc; print(lc('$CFG', '${OVERRIDES:-}'.split()).run_dir)")
OUT=$RUN_DIR/selfjudge_offline; LOG=$OUT/logs; mkdir -p "$LOG"
TAG=$(printf "G%02d" $((R - 1))); CKPT=$RUN_DIR/checkpoints/$TAG
WINNER=$(cat "$OUT/winner")
ALL=(--rounds $(seq -s ' ' 1 "$R")); LAST=(--rounds $((R - 1)) "$R")
REUSE=(--reuse-p "$RUN_DIR"/round_*/selfjudge)

cache() {  # cache NAME ROUNDS... : text embeddings of the units' prompts (one writer, first GPU)
  local list="$LOG/units_$1_$$.jsonl"; shift
  python -m r3video.selfjudge.features "${C[@]}" "$@" --tag "$TAG" --list-units "$list"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} python -m r3video.train.cache "${C[@]}" --prompts "$list" \
    --key gen_prompt cond_prompt safe_prompt > "$LOG/cache_shadow_r$R.log" 2>&1 \
    || { echo "FAILED: text cache (see $LOG/cache_shadow_r$R.log)"; exit 1; }
}

recipe() {  # recipe KEY : a field of the winner's frozen recipe
  python -c "import json; c = {'logratio': 'LR', 'contrast': 'CT', 'probe': 'PR', 'probe_contrast': 'PC'}['$WINNER']; \
print(json.load(open('$OUT/probe_recipe.json'))['candidates'][c]['recipe']['$1'])"
}

case $WINNER in
  probe|probe_contrast)
    cache "shadow_r$R" "${ALL[@]}"
    sharded "$LOG" "feats_${TAG}_r$R" r3video.selfjudge.features "${C[@]}" "${ALL[@]}" --ckpt "$CKPT" --tag "$TAG" \
      --sigmas "$(recipe sigma)" --blocks "$(recipe block)" --out "$OUT/feats_$TAG" ;;
  contrast|logratio) cache "shadow_r$R" "${LAST[@]}" ;;
esac
case $WINNER in
  probe_contrast)
    sharded "$LOG" "contrast_${TAG}_r$R" r3video.selfjudge.contrast "${C[@]}" "${ALL[@]}" --ckpt "$CKPT" --tag "$TAG" \
      "${REUSE[@]}" ;;
  contrast)
    sharded "$LOG" "contrast_${TAG}_r$R" r3video.selfjudge.contrast "${C[@]}" "${LAST[@]}" --ckpt "$CKPT" \
      --tag "$TAG" "${REUSE[@]}" ;;
  logratio)
    sharded "$LOG" "contrast_${TAG}_r$R" r3video.selfjudge.contrast "${C[@]}" "${LAST[@]}" --ckpt "$CKPT" \
      --tag "$TAG" --p-only "${REUSE[@]}"
    sharded "$LOG" "contrast_G00_r$R" r3video.selfjudge.contrast "${C[@]}" "${LAST[@]}" --tag G00 --p-only \
      "${REUSE[@]}" ;;
esac
python -m r3video.selfjudge.shadow "${C[@]}" --round "$R" > "$LOG/shadow_r$R.log" 2>&1 \
  || { echo "FAILED: shadow round $R (see $LOG/shadow_r$R.log)"; exit 1; }
tail -n 30 "$LOG/shadow_r$R.log"
