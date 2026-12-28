#!/usr/bin/env bash
# The local jury's pilot (r3video/eval/jury_local.py): every downloaded candidate labels the fixed pilot inputs on
# one GPU, then the fixed rule picks the two jurors (jurors.json). A candidate vLLM cannot run is skipped (logged).
#   bash scripts/jury_pilot.sh configs/wan13b.yaml
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/common.sh"
CFG=$1
P=$(python -c "from r3video.config import load_config; from r3video.eval.jury_local import pilot_dir; \
print(pilot_dir(load_config('$CFG')))")
IN=$(python -m r3video.eval.jury_local pilot-inputs --config "$CFG")
mkdir -p "$P/logs"
for NAME in $(python -c "from r3video.eval.jury_local import CANDIDATES; print(' '.join(CANDIDATES))"); do
  M=/workspace/models/$(python -c "from r3video.eval.jury_local import CANDIDATES; print(CANDIDATES['$NAME'][1])")
  [ -f "$M.done" ] || { echo "[jury_pilot] $NAME: not downloaded, skipped"; continue; }
  [ -f "$P/$NAME/eval.jsonl.done" ] && continue
  RA=$(python -c "from r3video.eval.jury_local import run_args; print(run_args('$NAME'))")   # "ENV...|overrides..."
  read -r -a ENVS <<< "${RA%%|*}"; read -r -a OVS <<< "${RA#*|}"
  env "${ENVS[@]}" CUDA_VISIBLE_DEVICES=${GPUS[0]} python -m r3video.judge.vlm_judge --config "$CFG" \
    --set "eval_judge.models=[$M]" "eval_judge.vllm_kwargs={}" "${OVS[@]}" --inputs "$IN" \
    --out "$P/$NAME/eval.jsonl" --prompt-key judge_prompt --backend eval_vllm > "$P/logs/$NAME.log" 2>&1 ||
    echo "[jury_pilot] $NAME: FAILED (see $P/logs/$NAME.log)"
done
python -m r3video.eval.jury_local pilot-report --config "$CFG"
