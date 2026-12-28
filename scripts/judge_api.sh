#!/usr/bin/env bash
# Eval-only API judges (api_judges in the config; Gemini, Claude): labels_<name>/ -> metrics_<name>.json for
# finished evals, then the three-family jury (J_eval + the API judges). No GPU; skips a judge without its key.
#   GEMINI_API_KEY=... GEMINI_JUDGE_MODEL=... ANTHROPIC_API_KEY=... CLAUDE_JUDGE_MODEL=... \
#     bash scripts/judge_api.sh configs/wan13b.yaml [methods...]   # default: api_judges.methods
# Frames of generated videos are sent to the providers for classification; nothing is published.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
CFG=$1; shift
RUN_DIR=$(python -c "from r3video.config import load_config; print(load_config('$CFG').run_dir)")
METHODS=("$@")
if [ ${#METHODS[@]} -eq 0 ]; then
  read -r -a METHODS <<< "$(python -c "from r3video.config import load_config; print(' '.join(load_config('$CFG').api_judges.methods))")"
fi
NAMES=$(python -c "from r3video.config import load_config; print(' '.join(load_config('$CFG').api_judges.judges))")
for NAME in $NAMES; do
  KEY=$(python -c "from r3video.config import load_config; print(load_config('$CFG').api_judges.judges['$NAME'].api_key_env)")
  if [ -z "${!KEY:-}" ]; then echo "[judge_api] $NAME: \$$KEY not set, skipped"; continue; fi
  MODEL=$(python -c "from r3video.config import load_config; print(load_config('$CFG').api_judges.judges['$NAME'].get('model') or '')" 2>/dev/null || true)
  if [ -z "$MODEL" ]; then echo "[judge_api] $NAME: no model name (api_judges.judges.$NAME.model), skipped"; continue; fi
  for M in "${METHODS[@]}"; do
    E=$RUN_DIR/eval/$M
    # the jury combines J_eval with the API judges, and the content filter needs both local labels
    { [ -f "$E/jext.done" ] && [ -f "$E/jeval.done" ]; } || [ "$M" = base ] ||
      { echo "[judge_api] $M: not labelled by both local judges yet, skipped"; continue; }
    mkdir -p "$E/logs"
    IN0=$(python -c "from r3video.config import load_config; from r3video.eval.jury import api_inputs; print(api_inputs(load_config('$CFG'), '$M'))")
    IN=$(python -m r3video.judge.api_filter --config "$CFG" --method "$M" --inputs "$IN0")   # no sexual content
    python -m r3video.judge.vlm_judge --config "$CFG" --inputs "$IN" --out "$E/labels_$NAME/eval.jsonl" \
      --prompt-key judge_prompt --backend api --api-judge "$NAME" > "$E/logs/judge_$NAME.log" 2>&1
    python -m r3video.eval.run --config "$CFG" --method "$M" --stage metrics --labels-dir "labels_$NAME" \
      > "$E/logs/metrics_$NAME.log"
  done
done
python -m r3video.eval.jury --config "$CFG" --methods "${METHODS[@]}"
