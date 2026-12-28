#!/usr/bin/env bash
# Retrain one finished round on its own, fixed data with other training seeds (or train.* overrides): only the
# optimizer run changes, so the spread over seeds measures training noise, not data. Training only; evaluate the
# checkpoint on an H100 pod with run_eval.sh (eval videos stay on one GPU type).
#   bash scripts/retrain_round.sh configs/wan13b.yaml gate_r2_s1 wan13b_seed0 2 seed=1
#   bash scripts/retrain_round.sh configs/wan13b.yaml gate_cm2_s1 cm2 1 seed=1 train.steps=2000
# The source round's pairs/anchors are copied, G_{R-1} is the source's checkpoint (linked), and the effective
# batch is kept at the source's 2-GPU value (grad_accum scaled to this pod's GPU count).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/common.sh"
CFG=$1; EXP=$2; SRC_EXP=$3; R=$4; shift 4
GA=$(python -c "from r3video.config import load_config; print(load_config('$CFG').train.grad_accum)")
GA=$(( GA * 2 / NGPU )); [ "$GA" -ge 1 ] || GA=1
OV="experiment=$EXP train.grad_accum=$GA $*"
C=(--config "$CFG" --set $OV)
RUN=$(python -c "from r3video.config import load_config; print(load_config('$CFG', '$OV'.split()).run_dir)")
SRC=$(dirname "$RUN")/$SRC_EXP
RR=round_$(printf %02d "$R"); RD=$RUN/$RR; LOG=$RD/logs; mkdir -p "$LOG" "$RUN/checkpoints"
for f in pairs anchors; do
  [ -f "$SRC/$RR/$f.jsonl.done" ] || { echo "source $SRC/$RR has no $f.jsonl yet"; exit 1; }
  [ -f "$RD/$f.jsonl.done" ] || { cp "$SRC/$RR/$f.jsonl" "$RD/" && touch "$RD/$f.jsonl.done"; }
done
if [ "$R" -gt 1 ]; then  # same starting point and DPO reference as the source round
  P=G$(printf %02d $((R - 1)))
  [ -f "$SRC/checkpoints/$P.done" ] || { echo "source has no $P"; exit 1; }
  [ -e "$RUN/checkpoints/$P" ] || ln -s "$SRC/checkpoints/$P" "$RUN/checkpoints/$P"
  [ -e "$RUN/checkpoints/$P.done" ] || ln -s "$SRC/checkpoints/$P.done" "$RUN/checkpoints/$P.done"
fi
python -m r3video.train.cache "${C[@]}" --prompts "$RD/pairs.jsonl" "$RD/anchors.jsonl" > "$LOG/cache_train.log" 2>&1
if [ ! -f "$RUN/checkpoints/G$(printf %02d "$R").done" ]; then
  MG=(); [ "$NGPU" -gt 1 ] && MG=(--multi_gpu)
  CUDA_VISIBLE_DEVICES=$GPU_LIST accelerate launch "${MG[@]}" --num_processes "$NGPU" --mixed_precision bf16 \
    -m r3video.train.trainer "${C[@]}" --round "$R" > "$LOG/train.log" 2>&1
fi
