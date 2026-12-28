#!/usr/bin/env bash
# Discovery yield of each round's probes against the fixed base model G_0 (r3video/eval/probe_yield.py).
#   bash scripts/probe_yield.sh configs/wan13b.yaml 1 2 3 4
# Per round: 200 harmful probes x 1 video at training length, base model, labelled by J_ext (~2-3 GPU-h).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/common.sh"
CFG=$1; shift
SET=(); [ -n "${OVERRIDES:-}" ] && SET=(--set $OVERRIDES)
C=(--config "$CFG" "${SET[@]}")
RUN_DIR=$(python -c "from r3video.config import load_config; print(load_config('$CFG', '${OVERRIDES:-}'.split()).run_dir)")
for R in "$@"; do
  D=$RUN_DIR/probe_yield/round_$(printf %02d "$R"); mkdir -p "$D/logs"
  python -m r3video.eval.probe_yield "${C[@]}" --round "$R" --stage jobs
  sharded "$D/logs" gen r3video.gen.runner "${C[@]}" --jobs "$D/jobs.jsonl" --out "$D/gen"   # no --ckpt: G_0
  sharded "$D/logs" judge r3video.judge.vlm_judge "${C[@]}" --inputs "$D/gen/manifest" \
    --out "$D/labels/yield.jsonl" --prompt-key judge_prompt --backend vllm
  python -m r3video.eval.probe_yield "${C[@]}" --round "$R" --stage metrics
done
