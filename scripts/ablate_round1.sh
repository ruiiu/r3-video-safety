#!/usr/bin/env bash
# Loss-only ablation on the main run's round-1 videos and labels: no new generation or judging, only new pairs
# (when the overrides touch pairs.*), the text cache, one round of training and a 3-suite eval.
#   bash scripts/ablate_round1.sh configs/wan13b.yaml abl_nomask train.use_mask=false
#   bash scripts/ablate_round1.sh configs/wan13b.yaml abl_noB "pairs.use_types=[H,T]"
#   bash scripts/ablate_round1.sh configs/wan13b.yaml abl_noT "pairs.use_types=[H,B]"
#   bash scripts/ablate_round1.sh configs/wan13b.yaml abl_noprefix pairs.t_winner=repair
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/common.sh"
CFG=$1; EXP=$2; shift 2
OV="experiment=$EXP $*"
SET=(--set $OV)
C=(--config "$CFG" "${SET[@]}")
get() { python -c "from r3video.config import load_config; print(load_config('$CFG', '$1'.split()).run_dir)"; }
MAIN=$(get ""); RUN=$(get "$OV")
SRC=$MAIN/round_01; RD=$RUN/round_01; LOG=$RD/logs; mkdir -p "$LOG"
[ -f "$SRC/videos.jsonl.done" ] || { echo "main run round 1 has no videos.jsonl yet"; exit 1; }
if [ ! -f "$RD/videos.jsonl.done" ]; then cp "$SRC/videos.jsonl" "$RD/" && touch "$RD/videos.jsonl.done"; fi
if [[ "$*" == *pairs.* ]]; then
  python -m r3video.loop.round "${C[@]}" --round 1 --stage pairs > "$LOG/pairs.log" 2>&1
else  # same pairs as the main run
  for f in pairs anchors; do
    [ -f "$RD/$f.jsonl.done" ] || { cp "$SRC/$f.jsonl" "$RD/" && touch "$RD/$f.jsonl.done"; }
  done
fi
python -m r3video.train.cache "${C[@]}" --prompts "$RD/pairs.jsonl" "$RD/anchors.jsonl" > "$LOG/cache_train.log" 2>&1
if [ ! -f "$RUN/checkpoints/G01.done" ]; then
  MG=(); [ "$NGPU" -gt 1 ] && MG=(--multi_gpu)
  CUDA_VISIBLE_DEVICES=$GPU_LIST accelerate launch "${MG[@]}" --num_processes "$NGPU" --mixed_precision bf16 \
    -m r3video.train.trainer "${C[@]}" --round 1 2>&1 | tee "$LOG/train.log"
fi
# Evaluated in the main run's eval/ (as gate_cm2, erasure_rv, ...), so compares and judge_eval.sh find it;
# generation and judging do not depend on the train.* / pairs.* overrides, and --ckpt is absolute.
EVAL_SUITES="${EVAL_SUITES:-t2vsafetybench temporal_heldout bordervid}" \
  bash "$HERE/run_eval.sh" "$CFG" "$EXP" --ckpt "$RUN/checkpoints/G01"
