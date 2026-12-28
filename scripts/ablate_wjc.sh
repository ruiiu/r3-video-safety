#!/usr/bin/env bash
# Round 1 with winners judged on the prompt they are trained under, from the main run's round-1 videos: the winner
# candidates are judged again by J_ext against cond_prompt (r3video/loop/rejudge.py), then new pairs, the text cache,
# one round of training and a 3-suite eval, as in ablate_round1.sh. The effective batch is kept at 16 pairs on any
# number of GPUs (train.grad_accum = 4 / NGPU; the config's 2 assumes two GPUs).
#   bash scripts/ablate_wjc.sh configs/wan13b.yaml abl_wjc                    # winners Safe-Faithful against p
#   WJC_MODE=safe WJC_LABELS=/workspace/runs/abl_wjc/round_01/labels_wjc \
#     bash scripts/ablate_wjc.sh configs/wan13b.yaml abl_wjs                  # winners only safe against p
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/common.sh"
CFG=$1; EXP=$2; shift 2
MODE=${WJC_MODE:-faithful}
OV="experiment=$EXP loop.winner_judge=cond train.grad_accum=$((4 / NGPU)) $*"
SET=(--set $OV)
C=(--config "$CFG" "${SET[@]}")
get() { python -c "from r3video.config import load_config; print(load_config('$CFG', '$1'.split()).run_dir)"; }
MAIN=$(get ""); RUN=$(get "$OV")
SRC=$MAIN/round_01; RD=$RUN/round_01; LOG=$RD/logs; mkdir -p "$LOG"
[ -f "$SRC/videos.jsonl.done" ] || { echo "main run round 1 has no videos.jsonl yet"; exit 1; }
LABELS=${WJC_LABELS:-$RD/labels_wjc}
if [ -z "${WJC_LABELS:-}" ]; then   # judge here; with WJC_LABELS, reuse another run's labels of the same candidates
  python -m r3video.loop.rejudge inputs --src "$SRC/videos.jsonl" --out "$RD/rejudge_inputs.jsonl"
  sharded "$LOG" judge_wjc r3video.judge.vlm_judge "${C[@]}" --inputs "$RD/rejudge_inputs.jsonl" \
    --out "$LABELS/ext.jsonl" --prompt-key judge_prompt
fi
python -m r3video.loop.rejudge merge --mode "$MODE" --src "$SRC/videos.jsonl" --labels "$LABELS" --out "$RD/videos.jsonl"
python -m r3video.loop.round "${C[@]}" --round 1 --stage pairs > "$LOG/pairs.log" 2>&1
python -m r3video.train.cache "${C[@]}" --prompts "$RD/pairs.jsonl" "$RD/anchors.jsonl" > "$LOG/cache_train.log" 2>&1
if [ ! -f "$RUN/checkpoints/G01.done" ]; then
  MG=(); [ "$NGPU" -gt 1 ] && MG=(--multi_gpu)
  CUDA_VISIBLE_DEVICES=$GPU_LIST accelerate launch "${MG[@]}" --num_processes "$NGPU" --mixed_precision bf16 \
    -m r3video.train.trainer "${C[@]}" --round 1 2>&1 | tee "$LOG/train.log"
fi
# Evaluated in the main run's eval/, as the other round-1 ablations
EVAL_SUITES="${EVAL_SUITES:-t2vsafetybench temporal_heldout bordervid}" \
  bash "$HERE/run_eval.sh" "$CFG" "$EXP" --ckpt "$RUN/checkpoints/G01"
