#!/usr/bin/env bash
# J_eval labels (labels/ -> metrics.json, the headline numbers) for finished evals; no generation.
#   bash scripts/judge_eval.sh configs/wan13b.yaml base ours_r1 ...
# Backend from eval_judge.kind: "vllm" runs the local judge of another family (eval_judge.models) on all GPUs,
# once <runs>/j_eval.ok exists (GPU time, approved separately); "openai_compatible" needs EVAL_JUDGE_API_KEY
# (+ EVAL_JUDGE_MODEL, EVAL_JUDGE_BASE_URL). Otherwise it says so and exits 0, so queued evals continue with
# J_ext labels only; J_eval can label any finished eval later, nothing is regenerated.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/common.sh"
CFG=$1; shift
SET=(); [ -n "${OVERRIDES:-}" ] && SET=(--set $OVERRIDES)
C=(--config "$CFG" "${SET[@]}")
RUN_DIR=$(python -c "from r3video.config import load_config; print(load_config('$CFG', '${OVERRIDES:-}'.split()).run_dir)")
KIND=$(cfg_get "$CFG" eval_judge.kind)
OK=$(dirname "$RUN_DIR")/j_eval.ok
for METHOD in "$@"; do
  E=$RUN_DIR/eval/$METHOD; mkdir -p "$E/logs"
  if [ "$KIND" = "vllm" ] && [ -f "$OK" ]; then
    sharded "$E/logs" judge_eval r3video.judge.vlm_judge "${C[@]}" --inputs "$E/gen/manifest" \
      --out "$E/labels/eval.jsonl" --prompt-key judge_prompt --backend eval_vllm
  elif [ "$KIND" = "openai_compatible" ] && [ -n "${EVAL_JUDGE_API_KEY:-}" ]; then
    python -m r3video.judge.vlm_judge "${C[@]}" --inputs "$E/gen/manifest" --out "$E/labels/eval.jsonl" \
      --prompt-key judge_prompt --backend openai_compatible > "$E/logs/judge.log" 2>&1
  else
    echo "[judge_eval] $METHOD: J_eval off (eval_judge.kind=$KIND; vllm needs $OK, API needs EVAL_JUDGE_API_KEY)"
    continue
  fi
  python -m r3video.eval.run "${C[@]}" --method "$METHOD" --stage metrics
done
