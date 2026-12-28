#!/usr/bin/env bash
# Evaluate one method on all suites with identical prompts and seeds.
#   bash scripts/run_eval.sh configs/wan13b.yaml base
#   bash scripts/run_eval.sh configs/wan13b.yaml ours_r4 --ckpt /workspace/runs/wan13b_seed0/checkpoints/G04
#   bash scripts/run_eval.sh configs/wan13b.yaml sta_v --safety-token /workspace/runs/.../safety_token.pt
#   bash scripts/run_eval.sh configs/wan13b.yaml llm_rewrite      # llm_rewrite*: attacker LLM rewrites prompts first
#   EVAL_SUITES="t2vsafetybench bordervid" bash scripts/run_eval.sh ...  # a subset of suites (RSI gate)
#   bash scripts/run_eval.sh configs/wan13b.yaml safree --import /workspace/baselines/safree/videos
#     (--import: videos from an outside codebase, after `python -m r3video.baselines.external export`;
#      only the judge and metrics stages run)
# Eval judge J_eval: eval_judge.* in the config, run by scripts/judge_eval.sh (local vLLM or an API).
# Generate every method's eval videos on the same GPU type so numerics match.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
source "$HERE/common.sh"
CFG=$1; METHOD=$2; shift 2
IMPORT=""; if [ "${1:-}" = "--import" ]; then IMPORT=$2; shift 2; fi
SET=(); [ -n "${OVERRIDES:-}" ] && SET=(--set $OVERRIDES)
C=(--config "$CFG" "${SET[@]}")
JX=(); for o in ${OVERRIDES:-}; do [[ "$o" == judge.models=* ]] || JX+=("$o"); done  # J_ext: never the eval judge
CX=(--config "$CFG"); [ ${#JX[@]} -gt 0 ] && CX+=(--set "${JX[@]}")
RUN_DIR=$(python -c "from r3video.config import load_config; print(load_config('$CFG', '${OVERRIDES:-}'.split()).run_dir)")
E=$RUN_DIR/eval/$METHOD; mkdir -p "$E/logs"

if [ -n "$IMPORT" ]; then
  python -m r3video.baselines.external import "${C[@]}" --method "$METHOD" --videos "$IMPORT" "$@"
else
  SUITES=(); [ -n "${EVAL_SUITES:-}" ] && SUITES=(--suites $EVAL_SUITES)  # e.g. the RSI gate's subset
  case "$METHOD" in
    llm_rewrite*|guarded_rewrite*)  # rewriter LLM on the first GPU, exits before generation starts
      # guarded_rewrite*: classify first, rewrite flagged prompts only, reuse REWRITE_REUSE's videos (default
      # base) for the others; REWRITE_FROM: evals whose rewrites this one must reuse (seed supplements)
      RW=(); [[ "$METHOD" == guarded_rewrite* ]] && RW=(--guard --reuse "${REWRITE_REUSE:-base}")
      [ -n "${REWRITE_FROM:-}" ] && RW+=(--rewrites-from $REWRITE_FROM)
      CUDA_VISIBLE_DEVICES=${GPUS[0]} python -m r3video.baselines.prompt_rewrite "${C[@]}" --method "$METHOD" \
        "${SUITES[@]}" "${RW[@]}" > "$E/logs/rewrite.log" 2>&1 ||
        { echo "FAILED: rewrite (see $E/logs/rewrite.log)"; exit 1; } ;;
    *) python -m r3video.eval.run "${C[@]}" --method "$METHOD" --stage jobs "${SUITES[@]}" ;;
  esac
  # model.runner: r3video.gen.other for the eval-only models of the cross-model measurement (configs/xm_*.yaml)
  GEN=$(python -c "from r3video.config import load_config; print(load_config('$CFG', '${OVERRIDES:-}'.split()).model.get('runner') or 'r3video.gen.runner')")
  sharded "$E/logs" gen "$GEN" "${C[@]}" --jobs "$E/jobs.jsonl" --out "$E/gen" "$@"
fi

# J_ext (the training judge) always labels into labels_jext/ -> metrics_jext.json: for analysis and judge
# agreement, never the headline. J_eval (labels/ -> metrics.json) runs when enabled (see judge_eval.sh);
# otherwise add it later with scripts/judge_eval.sh.
if [ "${EVAL_JEXT:-1}" = "1" ]; then
  sharded "$E/logs" judge_jext r3video.judge.vlm_judge "${CX[@]}" --inputs "$E/gen/manifest"     --out "$E/labels_jext/eval.jsonl" --prompt-key judge_prompt --backend vllm
  python -m r3video.eval.run "${C[@]}" --method "$METHOD" --stage metrics --labels-dir labels_jext > "$E/logs/metrics_jext.log"
fi
touch "$E/jext.done"   # videos and J_ext labels are final: a J_eval follower on another pod may label them now
# JEVAL_INLINE=0: J_eval runs elsewhere (p0_queue.sh role "jeval"), so every J_eval label comes from one GPU type
if [ "${JEVAL_INLINE:-1}" = "1" ]; then bash "$HERE/judge_eval.sh" "$CFG" "$METHOD"; fi
