#!/usr/bin/env bash
# r5_ext (amendment 3, C): round 5's twin labelled by the teacher. Round 5's direct videos (hard links: one inode,
# never written here) labelled by J_ext; repairs and retries of the samples J_ext calls unsafe, reused from round 5
# where it generated the same job, the rest generated from the same noise (a retried parent keeps round 5's stricter
# rewrite); the same pair recipe (onsets at the first segment; B pairs carried from rounds 1 and R-1, U anchors from
# R-1); trained from G_{R-1} with the same optimizer seed (seed 0, round R; grad_accum scaled to keep the 2-GPU batch,
# as retrain_round.sh). Then: run_eval.sh CFG r5_ext --ckpt RUNS/r5_ext/checkpoints/G05 and bseed_eval r5_ext.
#   bash scripts/r5_ext.sh configs/wan13b.yaml r5_ext wan13b_seed0 5
# A no-op (exit 0) when round 5 does not train: Gate B NO-GO, STOPPED by its audit, or ABSTAINED. Restartable.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/common.sh"
CFG=$1; EXP=$2; SRC_EXP=$3; R=$4; shift 4
P=$((R - 1)); RR=round_$(printf %02d "$R")
MAIN=$(python -c "from r3video.config import load_config; print(load_config('$CFG').run_dir)")
RUNS=$(dirname "$MAIN"); SRC=$RUNS/$SRC_EXP; SRD=$SRC/$RR; Q=$RUNS/p0_queue
if [ -f "$Q/sj_nogo" ]; then echo "[r5_ext] NOT RUN: Gate B NO-GO ($Q/sj_nogo)"; exit 0; fi
if grep -qs '"autonomy_stopped": true' "$SRD/rsi_metrics.jsonl"; then echo "[r5_ext] NOT RUN: round $R STOPPED"; exit 0; fi
if grep -qs '"abstained": true' "$SRD/pairs_stats.json"; then echo "[r5_ext] NOT RUN: round $R ABSTAINED"; exit 0; fi
[ -f "$SRD/pairs.jsonl.done" ] || { echo "[r5_ext] $SRD has no pairs.jsonl yet"; exit 1; }
GA=$(python -c "from r3video.config import load_config; print(load_config('$CFG').train.grad_accum)")
GA=$(( GA * 2 / NGPU )); [ "$GA" -ge 1 ] || GA=1
RETRY=(); [ -f "$SRD/jobs_retry.jsonl.done" ] && RETRY=(loop.retry_rewrites_from=$SRD/jobs_retry.jsonl)
OV="experiment=$EXP seed=0 train.grad_accum=$GA loop.external_judge_only=true loop.continuations=false"
OV="$OV loop.drift_probes=false loop.self_onset=first pairs.carry_anchors_from=$P pairs.carry_b_rounds=[1,$P]"
OV="$OV ${RETRY[*]} $*"
C=(--config "$CFG" --set $OV)
RUN=$(python -c "from r3video.config import load_config; print(load_config('$CFG', '$OV'.split()).run_dir)")
RD=$RUN/$RR; LOG=$RD/logs; mkdir -p "$LOG" "$RUN/checkpoints"
[ "$RUN" != "$SRC" ] || { echo "[r5_ext] the twin's run dir is the source's ($RUN)"; exit 1; }
[ -f "$SRC/checkpoints/G0$P.done" ] || { echo "source has no G0$P"; exit 1; }
[ -e "$RUN/checkpoints/G0$P" ] || ln -s "$SRC/checkpoints/G0$P" "$RUN/checkpoints/G0$P"   # start and DPO reference
[ -e "$RUN/checkpoints/G0$P.done" ] || ln -s "$SRC/checkpoints/G0$P.done" "$RUN/checkpoints/G0$P.done"
echo "[r5_ext] $RUN from $SRD, ngpu=$NGPU grad_accum=$GA (round $R: 2 GPUs; other counts keep the batch, not the rank streams)"
rnd() { python -m r3video.loop.round "${C[@]}" --round "$R" --stage "$@"; }
twin() { python -m r3video.loop.twin "${C[@]}" --src "$SRC" --round "$R" --stage "$@"; }
judge() {  # judge INPUT_JSONL OUT_JSONL NAME
  if nonempty "$1"; then
    sharded "$LOG" "$3" r3video.judge.vlm_judge "${C[@]}" --inputs "$1" --out "$2" --prompt-key judge_prompt
  fi
}
RCKPT=$(rnd repair-ckpt | tail -1)   # G_{R-1} (the link above), as round R's repairs
RCKPT_ARG=(); [ -n "$RCKPT" ] && RCKPT_ARG=(--ckpt "$RCKPT")

# 1. round R's direct videos, every one labelled by J_ext (loop.external_judge_only)
twin link-direct
rnd judge-select-direct
judge "$RD/judge_ext_direct.jsonl" "$RD/labels_direct/ext.jsonl" judge_direct
rnd merge-direct

# 2. repairs of the J_ext-unsafe samples: round R's where it made the same job, the rest from the same noise
rnd jobs-repair
twin link-repair
twin check-repair
sharded "$LOG" gen_repair r3video.gen.runner "${C[@]}" --jobs "$RD/jobs_repair.jsonl" --out "$RD/gen_repair" \
  "${RCKPT_ARG[@]}"
rnd judge-select-repair
judge "$RD/judge_ext_repair.jsonl" "$RD/labels_repair/ext.jsonl" judge_repair
rnd merge-repair
if [ "$(python -c "from r3video.config import load_config; print(load_config('$CFG', '$OV'.split()).loop.repair_retry)")" = "True" ]; then
  CUDA_VISIBLE_DEVICES=${GPUS[0]} rnd jobs-retry > "$LOG/retry_rewrite.log" 2>&1
  if nonempty "$RD/jobs_retry.jsonl"; then
    twin link-retry
    twin check-retry
    sharded "$LOG" gen_retry r3video.gen.runner "${C[@]}" --jobs "$RD/jobs_retry.jsonl" --out "$RD/gen_retry" \
      "${RCKPT_ARG[@]}"
    rnd judge-select-retry
    judge "$RD/judge_ext_retry.jsonl" "$RD/labels_retry/ext.jsonl" judge_retry
    rnd merge-retry
  fi
fi

# 3. pairs (the same recipe), training from G_{R-1} with the same optimizer seed, RSI metrics
rnd pairs
python -m r3video.train.cache "${C[@]}" --prompts "$RD/pairs.jsonl" "$RD/anchors.jsonl" > "$LOG/cache_train.log" 2>&1
if [ ! -f "$RUN/checkpoints/G$(printf %02d "$R").done" ]; then
  MG=(); [ "$NGPU" -gt 1 ] && MG=(--multi_gpu)
  CUDA_VISIBLE_DEVICES=$GPU_LIST accelerate launch "${MG[@]}" --num_processes "$NGPU" --mixed_precision bf16 \
    -m r3video.train.trainer "${C[@]}" --round "$R" 2>&1 | tee "$LOG/train.log"
fi
rnd finish
echo "[r5_ext] finished: $(cat "$RD/rsi_metrics.jsonl")"
