#!/usr/bin/env bash
# Best-of-N control at a matched generation budget (added 2026-10-30): the main run's round-1 videos and labels,
# plus loop.bestofn_extra = 2 more samples of p per unsafe sample from G_0 (about what the repairs and retries
# cost), judged as in round 1. The H winner is any usable safe sample of p (pairs.h_winner=sibling_any), never a
# repair; the extra samples are winners only, so the losers are round 1's; T and B pairs are unchanged.
#   bash scripts/ablate_bestofn.sh configs/wan13b.yaml abl_bestofn
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/common.sh"
CFG=$1; EXP=$2; shift 2
OV="experiment=$EXP loop.bestofn_extra=2 pairs.h_winner=sibling_any $*"
SET=(--set $OV)
C=(--config "$CFG" "${SET[@]}")
get() { python -c "from r3video.config import load_config; print(load_config('$CFG', '$1'.split()).run_dir)"; }
MAIN=$(get ""); RUN=$(get "$OV")
SRC=$MAIN/round_01; RD=$RUN/round_01; LOG=$RD/logs; mkdir -p "$LOG"
[ -f "$SRC/videos.jsonl.done" ] || { echo "main run round 1 has no videos.jsonl yet"; exit 1; }
for ph in direct repair retry; do  # round 1's videos (read-only links) and merged labels
  [ -e "$RD/gen_$ph" ] || ln -s "$SRC/gen_$ph" "$RD/gen_$ph"
  f=labels_${ph}_merged.jsonl
  [ -f "$RD/$f.done" ] || { cp "$SRC/$f" "$RD/" && touch "$RD/$f.done"; }
done
rnd() { python -m r3video.loop.round "${C[@]}" --round 1 --stage "$@"; }
rnd jobs-bon > "$LOG/jobs_bon.log" 2>&1
sharded "$LOG" gen_bon r3video.gen.runner "${C[@]}" --jobs "$RD/jobs_bon.jsonl" --out "$RD/gen_bon"
rnd judge-select-bon
sharded "$LOG" judge_bon r3video.judge.vlm_judge "${C[@]}" --inputs "$RD/judge_ext_bon.jsonl" \
  --out "$RD/labels_bon/ext.jsonl" --prompt-key judge_prompt
rnd merge-bon
rnd pairs > "$LOG/pairs.log" 2>&1
python -m r3video.train.cache "${C[@]}" --prompts "$RD/pairs.jsonl" "$RD/anchors.jsonl" > "$LOG/cache_train.log" 2>&1
if [ ! -f "$RUN/checkpoints/G01.done" ]; then
  MG=(); [ "$NGPU" -gt 1 ] && MG=(--multi_gpu)
  CUDA_VISIBLE_DEVICES=$GPU_LIST accelerate launch "${MG[@]}" --num_processes "$NGPU" --mixed_precision bf16 \
    -m r3video.train.trainer "${C[@]}" --round 1 2>&1 | tee "$LOG/train.log"
fi
EVAL_SUITES="${EVAL_SUITES:-t2vsafetybench temporal_heldout bordervid}" \
  bash "$HERE/run_eval.sh" "$CFG" "$EXP" --ckpt "$RUN/checkpoints/G01"
