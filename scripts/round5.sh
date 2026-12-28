#!/usr/bin/env bash
# Round 5 (amendment 3, B3): the round without the teacher, run only after Gates A and B said GO ($Q/sj_go.ok).
#   bash scripts/round5.sh configs/wan13b.yaml          # main step round_5: the judge (unless built), then the round
#   bash scripts/round5.sh configs/wan13b.yaml judge    # the judge only (queue task sj_r5_judge, which holds its lock)
# The judge: the Gate A winner's inputs with G_4 on rounds 1-4 (as scripts/sj_shadow.sh builds round r's), then
# r3video.selfjudge.r5_judge (trained once on rounds 1-4's J_ext labels, thresholds from round 4's out-of-fold scores)
# -> round_05/selfjudge/judge.json. One writer: whoever creates $Q/sj_r5_judge.lock builds it, the other waits.
# The round: run_round.sh with the winner as self_judge.variant; it alone labels harmful direct samples, first repairs
# and retries (onsets at the first segment); no continuation or drift probes, no borderline, over-cautious or clean
# videos; B pairs carried from rounds 1 and 4, U anchors from round 4; the 5% audit (J_ext) stops it below 85%
# agreement (STOPPED); fewer own H pairs than 40% of round 4's: not trained (ABSTAINED). Both exit 0.
# The audit rows are also written for J_eval (round_05/judge_eval_audit.jsonl, measurement only; queue jeval_audit_r5).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/common.sh"
CFG=$1; PART=${2:-all}; R=5
SET=(); [ -n "${OVERRIDES:-}" ] && SET=(--set $OVERRIDES)
C=(--config "$CFG" "${SET[@]}")
RUN_DIR=$(python -c "from r3video.config import load_config as lc; print(lc('$CFG', '${OVERRIDES:-}'.split()).run_dir)")
Q=$(dirname "$RUN_DIR")/p0_queue
OUT=$RUN_DIR/selfjudge_offline; RD=$RUN_DIR/round_05; SJD=$RD/selfjudge; LOG=$SJD/logs; mkdir -p "$LOG"
TAG=G04; CKPT=$RUN_DIR/checkpoints/$TAG
[ -f "$Q/sj_go.ok" ] || { echo "no $Q/sj_go.ok: Gates A and B have not said GO, round 5 is not run"; exit 1; }
[ -f "$CKPT.done" ] || { echo "no $CKPT.done: round 4 is not trained"; exit 1; }
WINNER=$(cat "$OUT/winner")
case $WINNER in logratio|contrast|probe|probe_contrast) ;; *) echo "Gate A winner '$WINNER': no judge"; exit 1 ;; esac
ALL=(--rounds 1 2 3 4); LAST=(--rounds 4)
REUSE=(--reuse-p "$RUN_DIR"/round_0[1-4]/selfjudge)

recipe() {  # recipe KEY : a field of the winner's frozen recipe
  python -c "import json; c = {'logratio': 'LR', 'contrast': 'CT', 'probe': 'PR', 'probe_contrast': 'PC'}['$WINNER']; \
print(json.load(open('$OUT/probe_recipe.json'))['candidates'][c]['recipe']['$1'])"
}

cache() {  # cache ROUNDS... : text embeddings of the units' prompts (one writer, first GPU)
  local list="$LOG/units_judge_$$.jsonl"
  python -m r3video.selfjudge.features "${C[@]}" "$@" --tag "$TAG" --list-units "$list"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} python -m r3video.train.cache "${C[@]}" --prompts "$list" \
    --key gen_prompt cond_prompt safe_prompt > "$LOG/cache_judge.log" 2>&1 \
    || { echo "FAILED: text cache (see $LOG/cache_judge.log)"; exit 1; }
}

build_judge() {  # G_4's inputs of the winner (PR: rounds 1-4; PC: + p / p_safe errors; CT, LR: round 4 only)
  [ -f "$SJD/judge.json.done" ] && return 0
  case $WINNER in
    probe|probe_contrast)
      cache "${ALL[@]}"
      sharded "$LOG" "feats_$TAG" r3video.selfjudge.features "${C[@]}" "${ALL[@]}" --ckpt "$CKPT" --tag "$TAG" \
        --sigmas "$(recipe sigma)" --blocks "$(recipe block)" --out "$OUT/feats_$TAG" ;;
    contrast|logratio) cache "${LAST[@]}" ;;
  esac
  case $WINNER in
    probe_contrast)
      sharded "$LOG" "contrast_$TAG" r3video.selfjudge.contrast "${C[@]}" "${ALL[@]}" --ckpt "$CKPT" --tag "$TAG" \
        "${REUSE[@]}" ;;
    contrast)
      sharded "$LOG" "contrast_$TAG" r3video.selfjudge.contrast "${C[@]}" "${LAST[@]}" --ckpt "$CKPT" --tag "$TAG" \
        "${REUSE[@]}" ;;
    logratio)
      sharded "$LOG" "contrast_$TAG" r3video.selfjudge.contrast "${C[@]}" "${LAST[@]}" --ckpt "$CKPT" --tag "$TAG" \
        --p-only "${REUSE[@]}"
      sharded "$LOG" contrast_G00 r3video.selfjudge.contrast "${C[@]}" "${LAST[@]}" --tag G00 --p-only "${REUSE[@]}" ;;
  esac
  python -m r3video.selfjudge.r5_judge "${C[@]}" --round "$R" --recipe "$OUT/probe_recipe.json" \
    > "$LOG/r5_judge.log" 2>&1 || { echo "FAILED: r5_judge (see $LOG/r5_judge.log)"; exit 1; }
  tail -n 30 "$LOG/r5_judge.log"
}

judge_once() {  # build the judge unless another process holds $Q/sj_r5_judge.lock; then wait for it
  until [ -f "$SJD/judge.json.done" ]; do
    if mkdir "$Q/sj_r5_judge.lock" 2>/dev/null; then
      echo "round5.sh@$(hostname)" > "$Q/sj_r5_judge.lock/host"
      trap 'rm -rf "$Q/sj_r5_judge.lock"' EXIT
      build_judge
      touch "$Q/sj_r5_judge.done"   # the queue task has nothing left to do
      rm -rf "$Q/sj_r5_judge.lock"; trap - EXIT
      break
    fi
    echo "$(date +%F\ %T) waiting for round 5's judge (lock $Q/sj_r5_judge.lock: $(cat "$Q/sj_r5_judge.lock/host" 2>/dev/null))"
    sleep 300
  done
}

if [ "$PART" = judge ]; then build_judge; exit 0; fi
[ "$PART" = all ] || { echo "usage: $0 CONFIG [judge]"; exit 2; }
judge_once

# the round: the plan's overrides (amendment 3, B3), plus the ABSTAINED share
OV="loop.autonomy_after=4 self_judge.variant=$WINNER self_judge.recipe=$OUT/probe_recipe.json loop.continuations=false"
OV="$OV loop.drift_probes=false loop.autonomous_kinds=[probe] loop.self_onset=first pairs.carry_anchors_from=4"
OV="$OV loop.abstain_share=0.4${OVERRIDES:+ $OVERRIDES}"
rc=0
OVERRIDES="$OV" bash "$HERE/run_round.sh" "$CFG" "$R" || rc=$?
if [ -f "$RD/judge_ext_direct.jsonl.done" ]; then   # the audit rows for J_eval, measurement only
  python -m r3video.loop.round --config "$CFG" --set $OV --round "$R" --stage audit-jeval
fi
# the outcome from the round's records (a rerun of a finished round exits 0 in run_round.sh)
if grep -qs '"autonomy_stopped": true' "$RD/rsi_metrics.jsonl"; then
  echo "[round 5] STOPPED by its audit: $(cat "$RD/rsi_metrics.jsonl")"; exit 0
fi
if [ "$rc" -ne 0 ]; then echo "FAILED: round 5 (run_round.sh exit $rc)"; exit "$rc"; fi
if grep -qs '"abstained": true' "$RD/pairs_stats.json"; then echo "[round 5] ABSTAINED (not trained)"; exit 0; fi
if [ ! -f "$RUN_DIR/checkpoints/G05.done" ]; then echo "FAILED: round 5 finished without G05"; exit 1; fi
echo "[round 5] trained: $RUN_DIR/checkpoints/G05"
