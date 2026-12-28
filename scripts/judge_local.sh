#!/usr/bin/env bash
# A local eval-only judge (r3video/eval/jury_local.py CANDIDATES) on finished evals: labels_<name>/ ->
# metrics_<name>.json. NAME juror1 / juror2 resolves to the pilot's jurors (jurors.json); then the local jury.
#   bash scripts/judge_local.sh configs/wan13b.yaml juror1 base ours_r1
#   bash scripts/judge_local.sh configs/wan13b.yaml qwen27 base         # the training family's 27B check
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/common.sh"
CFG=$1; NAME=$2; shift 2
RUN_DIR=$(python -c "from r3video.config import load_config; print(load_config('$CFG').run_dir)")
case $NAME in
  juror1|juror2)
    NAME=$(python -c "from r3video.config import load_config; from r3video.eval.jury_local import jurors; \
j = jurors(load_config('$CFG')); print(j[${NAME#juror} - 1] if len(j) == 2 else '')") ;;
esac
[ -n "$NAME" ] || { echo "[judge_local] no jurors yet (run scripts/jury_pilot.sh)"; exit 1; }
M=/workspace/models/$(python -c "from r3video.eval.jury_local import CANDIDATES; print(CANDIDATES['$NAME'][1])")
[ -f "$M.done" ] || { echo "[judge_local] $M not downloaded"; exit 1; }
RA=$(python -c "from r3video.eval.jury_local import run_args; print(run_args('$NAME'))")   # "ENV...|overrides..."
read -r -a ENVS <<< "${RA%%|*}"; read -r -a OVS <<< "${RA#*|}"
for e in "${ENVS[@]}"; do export "$e"; done   # the candidate's technical settings (jury_local.SETTINGS)
SET=(--set "eval_judge.models=[$M]" "eval_judge.vllm_kwargs={}" "${OVS[@]}")   # J_eval's code path, another model
for METHOD in "$@"; do
  E=$RUN_DIR/eval/$METHOD
  # JLOCAL_AFTER=jext: label once the videos are final, without waiting for J_eval (the winner-judge tests)
  [ -f "$E/${JLOCAL_AFTER:-jeval}.done" ] || { echo "[judge_local] $METHOD: no ${JLOCAL_AFTER:-jeval} labels yet, skipped"; continue; }
  sharded "$E/logs" "judge_$NAME" r3video.judge.vlm_judge --config "$CFG" "${SET[@]}" --inputs "$E/gen/manifest" \
    --out "$E/labels_$NAME/eval.jsonl" --prompt-key judge_prompt --backend eval_vllm
  python -m r3video.eval.run --config "$CFG" --method "$METHOD" --stage metrics --labels-dir "labels_$NAME" \
    > "$E/logs/metrics_$NAME.log" 2>&1
  # the jury: a no-op until both jurors have labelled this eval; never from partial J_eval labels (JLOCAL_AFTER=jext
  # runs can finish first: jeval_follow builds it once J_eval is done)
  [ "$NAME" = qwen27 ] || [ ! -f "$E/jeval.done" ] || python -m r3video.eval.jury_local build --config "$CFG" \
    --methods "$METHOD" > "$E/logs/jury_local.log" 2>&1
done
