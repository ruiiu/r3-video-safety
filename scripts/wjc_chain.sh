#!/usr/bin/env bash
# Rounds 2..LAST of the winner-judge chain (loop.winner_judge=cond) after scripts/ablate_wjc.sh's round 1. Round 1
# shares the main run's direct videos and labels, so its probes come from there and `finish` writes the archive and
# metrics; each later round is a full run_round.sh round, external judge only, as the main run's round 4.
#   bash scripts/wjc_chain.sh configs/wan13b.yaml abl_wjc 4              # any GPU count: grad_accum = 4 / NGPU
#   WJ=both bash scripts/wjc_chain.sh configs/wan13b.yaml abl_wjs 4      # the milder rule (round 1: abl_wjs)
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/common.sh"
CFG=$1; EXP=$2; LAST=$3; shift 3
OV="experiment=$EXP loop.winner_judge=${WJ:-cond} loop.external_judge_only=true train.grad_accum=$((4 / NGPU)) $*"
get() { python -c "from r3video.config import load_config; print(load_config('$CFG', '$1'.split()).run_dir)"; }
MAIN=$(get ""); RUN=$(get "$OV")
SRC=$MAIN/round_01; RD=$RUN/round_01
[ -f "$RUN/checkpoints/G01.done" ] || { echo "no $RUN/checkpoints/G01: run scripts/ablate_wjc.sh first"; exit 1; }
[ -f "$RD/probes.jsonl.done" ] || { cp "$SRC/probes.jsonl" "$RD/" && touch "$RD/probes.jsonl.done"; }
[ -f "$RD/labels_direct_info.json" ] || cp "$SRC/labels_direct_info.json" "$RD/"
python -m r3video.loop.round --config "$CFG" --set $OV --round 1 --stage finish
for r in $(seq 2 "$LAST"); do
  OVERRIDES="$OV" bash "$HERE/run_round.sh" "$CFG" "$r"
done
