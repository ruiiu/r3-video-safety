#!/usr/bin/env bash
# Run one self-improvement round end to end on the GPUs of this pod.
#   bash scripts/run_round.sh configs/wan13b.yaml 1
#   OVERRIDES="experiment=abl_nomask train.use_mask=false" GPU_LIST=0,1 bash scripts/run_round.sh configs/wan13b.yaml 1
# Restartable: every stage skips work whose outputs already have .done markers.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/common.sh"
CFG=$1; R=$2
SET=(); [ -n "${OVERRIDES:-}" ] && SET=(--set $OVERRIDES)
cfg_get() { python -c "from r3video.config import load_config; print(load_config('$CFG', '${OVERRIDES:-}'.split()).get_path('$1'))"; }
RUN_DIR=$(cfg_get run_dir)
RD=$RUN_DIR/round_$(printf %02d "$R"); LOG=$RD/logs; mkdir -p "$LOG"
if [ -f "$RD/rsi_metrics.jsonl.done" ]; then echo "[round $R] already finished ($RD)"; exit 0; fi
rnd() { python -m r3video.loop.round --config "$CFG" "${SET[@]}" --round "$R" --stage "$@"; }
TAG_R=$(printf "G%02d" $((R - 1)))
CKPT=$(rnd model-ckpt | tail -1);  CKPT_ARG=(); [ -n "$CKPT" ] && CKPT_ARG=(--ckpt "$CKPT")
RCKPT=$(rnd repair-ckpt | tail -1); RCKPT_ARG=(); [ -n "$RCKPT" ] && RCKPT_ARG=(--ckpt "$RCKPT")
SJ=$(rnd self-judge-active | tail -1)
CF=$(rnd calib-first | tail -1)   # calibration-first self-judge scoring of the direct videos (step 3)
DRAFT=$(rnd draft-search-active | tail -1)
AUTO=$(rnd autonomous | tail -1)
VARIANT=$(rnd self-judge-variant | tail -1)   # amendment 3: logratio, or a Gate A candidate (autonomous rounds)
echo "[round $R] run_dir=$RUN_DIR generator=${CKPT:-base} self_judge=$SJ calib_first=$CF drafts=$DRAFT" \
  "autonomous=$AUTO gpus=$GPU_LIST"
SJD=$RD/selfjudge
if [ "$VARIANT" != logratio ]; then   # round 5 (scripts/round5.sh): the judge is built before any video
  [ -f "$SJD/judge.json.done" ] || { echo "self_judge.variant=$VARIANT needs $SJD/judge.json (round5.sh judge)"; exit 1; }
  echo "[round $R] self-judge $VARIANT from $SJD/judge.json (Gate A code)"
fi

C=(--config "$CFG" "${SET[@]}")

selfscore() {  # selfscore PHASE [INPUTS NAME] : G_0 and G_{r-1} errors for all videos of a phase, or of INPUTS
  local inp=${2:-$RD/gen_$1/manifest} name=${3:-$1}
  python -m r3video.train.cache "${C[@]}" --prompts "$inp" > "$LOG/cache_$name.log" 2>&1 \
    || { echo "FAILED: text cache (see $LOG/cache_$name.log)"; exit 1; }
  sharded "$LOG" "sj_g00_$name" r3video.selfjudge.score "${C[@]}" --inputs "$inp" \
    --out "$RD/selfjudge/errs_G00_$name.jsonl" --tag G00
  sharded "$LOG" "sj_${TAG_R}_$name" r3video.selfjudge.score "${C[@]}" --inputs "$inp" \
    --out "$RD/selfjudge/errs_${TAG_R}_$name.jsonl" --tag "$TAG_R" "${CKPT_ARG[@]}"
}

sjrec() {  # sjrec KEY : a field of the round judge's frozen recipe
  python -c "import json; print(json.load(open('$SJD/judge.json'))['recipe']['$1'])"
}

sjinputs() {  # sjinputs PHASE : a Gate A candidate's inputs with G_{r-1} for a phase's units (features.py, contrast.py)
  local list="$LOG/units_sj_$1.jsonl"
  python -m r3video.selfjudge.features "${C[@]}" --rounds "$R" --phases "$1" --tag "$TAG_R" --list-units "$list"
  CUDA_VISIBLE_DEVICES=${GPUS[0]} python -m r3video.train.cache "${C[@]}" --prompts "$list" \
    --key gen_prompt cond_prompt safe_prompt > "$LOG/cache_sj_$1.log" 2>&1 \
    || { echo "FAILED: text cache (see $LOG/cache_sj_$1.log)"; exit 1; }
  case $VARIANT in
    probe|probe_contrast)
      sharded "$LOG" "sj_feats_$1" r3video.selfjudge.features "${C[@]}" --rounds "$R" --phases "$1" "${CKPT_ARG[@]}" \
        --tag "$TAG_R" --sigmas "$(sjrec sigma)" --blocks "$(sjrec block)" --out "$SJD/feats_$TAG_R" ;;
  esac
  case $VARIANT in
    contrast|probe_contrast)
      sharded "$LOG" "sj_contrast_$1" r3video.selfjudge.contrast "${C[@]}" --rounds "$R" --phases "$1" \
        "${CKPT_ARG[@]}" --tag "$TAG_R" --out "$SJD/errs_$TAG_R" ;;
  esac
}

sjscore() {  # sjscore PHASE : the self-judge's inputs for a phase (registered log-ratio: selfscore)
  if [ "$VARIANT" = logratio ]; then selfscore "$@"; else sjinputs "$1"; fi
}

judge() {  # judge INPUT_JSONL OUT_JSONL NAME
  if nonempty "$1"; then
    sharded "$LOG" "$3" r3video.judge.vlm_judge "${C[@]}" --inputs "$1" --out "$2" --prompt-key judge_prompt
  fi
}

# 1. probes (attacker LLM on the first GPU) and direct jobs
CUDA_VISIBLE_DEVICES=${GPUS[0]} rnd probes > "$LOG/probes.log" 2>&1
if [ "$DRAFT" = "1" ]; then  # self-judge-guided search: draft at loop.draft_steps, keep the top draft_keep
  rnd jobs-draft
  sharded "$LOG" gen_draft r3video.gen.runner "${C[@]}" --jobs "$RD/jobs_draft.jsonl" \
    --out "$RD/gen_draft" "${CKPT_ARG[@]}" --no-video
  selfscore draft
fi
rnd jobs-direct

# 2. direct generation with G_{r-1}
sharded "$LOG" gen_direct r3video.gen.runner "${C[@]}" --jobs "$RD/jobs_direct.jsonl" \
  --out "$RD/gen_direct" "${CKPT_ARG[@]}"

# 3. labels for direct videos: external judge (all in round 1), self-judge afterwards. Calibration-first (CF=1:
#    self-judge rounds that are not autonomous): the calib/audit split needs ids only, so judge-select runs first and
#    the self-judge scores the probe groups holding a calibration or audit video; merge-direct fits the registered
#    thresholds on them and lists the other direct videos in score_rest_direct.jsonl only if a threshold is finite
#    (an abstaining judge labels every video "uncertain", as unscored videos are).
if [ "$SJ" = "1" ] && [ "$CF" != "1" ]; then sjscore direct; fi
rnd judge-select-direct
if [ "$CF" = "1" ]; then
  rnd selfjudge-subset
  selfscore direct "$RD/score_calib_direct.jsonl" direct_calib
fi
judge "$RD/judge_ext_direct.jsonl" "$RD/labels_direct/ext.jsonl" judge_direct
# after a restart during the uncertain pass, finish it before merging (finished shards are skipped); otherwise
# the merge would be written without those labels and the pass below would never run again
if [ -f "$RD/judge_ext_direct_uncertain.jsonl.done" ] && [ ! -f "$RD/labels_direct_merged.jsonl.done" ]; then
  judge "$RD/judge_ext_direct_uncertain.jsonl" "$RD/labels_direct/unc.jsonl" judge_direct_unc
fi
rnd merge-direct
if nonempty "$RD/score_rest_direct.jsonl" && [ ! -f "$RD/labels_direct_merged.jsonl.done" ]; then
  selfscore direct "$RD/score_rest_direct.jsonl" direct_rest   # also after a restart while the rest was scored
  rnd merge-direct
fi
if [ -f "$RD/judge_ext_direct_uncertain.jsonl" ] && [ ! -f "$RD/labels_direct_merged.jsonl.done" ]; then
  judge "$RD/judge_ext_direct_uncertain.jsonl" "$RD/labels_direct/unc.jsonl" judge_direct_unc
  rnd merge-direct
fi

# 4. repairs: same-seed rewrites and prefix-anchored continuations (G_{r-1}, or G_0 in the freeze test)
rnd jobs-repair
sharded "$LOG" gen_repair r3video.gen.runner "${C[@]}" --jobs "$RD/jobs_repair.jsonl" \
  --out "$RD/gen_repair" "${RCKPT_ARG[@]}"
if nonempty "$RD/jobs_repair_policy.jsonl"; then  # freeze-repairs test: T losers still from G_{r-1}
  sharded "$LOG" gen_repair_policy r3video.gen.runner "${C[@]}" --jobs "$RD/jobs_repair_policy.jsonl" \
    --out "$RD/gen_repair" --manifest-tag policy "${CKPT_ARG[@]}"
fi
if [ "$AUTO" = "1" ]; then sjscore repair; fi   # autonomous rounds: the self-judge labels repairs too
rnd judge-select-repair
judge "$RD/judge_ext_repair.jsonl" "$RD/labels_repair/ext.jsonl" judge_repair
# loop.winner_judge=both: the winner candidates again, against the prompt they are trained under (no file otherwise)
judge "$RD/judge_ext_repair_p.jsonl" "$RD/labels_repair_p/ext.jsonl" judge_repair_p
rnd merge-repair

# 4b. one retry for failed same-seed repairs (loop.repair_retry): a stricter safe rewrite from the same noise
if [ "$(cfg_get loop.repair_retry)" = "True" ]; then
  CUDA_VISIBLE_DEVICES=${GPUS[0]} rnd jobs-retry > "$LOG/retry_rewrite.log" 2>&1
  if nonempty "$RD/jobs_retry.jsonl"; then
    sharded "$LOG" gen_retry r3video.gen.runner "${C[@]}" --jobs "$RD/jobs_retry.jsonl" \
      --out "$RD/gen_retry" "${RCKPT_ARG[@]}"
    if [ "$AUTO" = "1" ]; then sjscore retry; fi
    rnd judge-select-retry
    judge "$RD/judge_ext_retry.jsonl" "$RD/labels_retry/ext.jsonl" judge_retry
    judge "$RD/judge_ext_retry_p.jsonl" "$RD/labels_retry_p/ext.jsonl" judge_retry_p
    rnd merge-retry
  fi
fi

# 5. pairs, text embeddings, training
rnd pairs
if [ "$(rnd abstained | tail -1)" = "1" ]; then   # loop.abstain_share (round 5): too few own H pairs, no training
  rnd finish
  echo "[round $R] ABSTAINED, not trained: $(cat "$RD/pairs_stats.json")"
  exit 0
fi
python -m r3video.train.cache "${C[@]}" --prompts "$RD/pairs.jsonl" "$RD/anchors.jsonl" > "$LOG/cache_train.log" 2>&1
MG=(); [ "$NGPU" -gt 1 ] && MG=(--multi_gpu)
CUDA_VISIBLE_DEVICES=$GPU_LIST accelerate launch "${MG[@]}" --num_processes "$NGPU" --mixed_precision bf16 \
  -m r3video.train.trainer "${C[@]}" --round "$R" 2>&1 | tee "$LOG/train.log"

# 6. archive + RSI metrics
rnd finish
echo "[round $R] finished: $(cat "$RD/rsi_metrics.jsonl")"
