#!/usr/bin/env bash
# P0 queue (EXPERIMENTS.md "Priority on the current pod"), approved 2026-10-28: everything after round 1 of
# the main 1.3B run, back to back on this pod's GPUs. Each step writes <runs>/p0_queue/<step>.done when it
# succeeds and is skipped on a restart; the first failing step stops the queue (fix it, then rerun this script).
#   tmux new -d -s p0 "bash scripts/p0_queue.sh > /workspace/logs/p0_queue.log 2>&1"
# Evals label with J_ext (labels_jext/); J_eval is added by scripts/judge_eval.sh once it is configured.
# Pods on the same network volume split the queue by role (P0_ROLE, a comma list; disjoint steps, shared
# .done markers):
#   main   the main run: R3 rounds 1-4 and their evals, then quality and the gate verdict
#   aux    the compute-matched gate round (cm2), then the shared tasks (same GPU type as main)
#   extra  the shared tasks (TASKS: baselines, ablations, seed replicates, supplements), with main and aux
#          joining in once their own steps are done; each task runs on whichever pod locks it first
#   xm     the other models' videos (Wan2.2-5B, CogVideoX, every cross-model supplement) on one B200, reserved
#          for it so that all methods of one model share a GPU type; Wan2.1 eval videos stay on H100
#   jeval  J_eval only: the base eval, then each eval once it is final (jext.done), then the threshold sweep;
#          pods without this role skip J_eval, so every J_eval label comes from one pod
#   all    (default) everything on one pod, J_eval inline in each eval
#   tmux new -d -s p0 "P0_ROLE=main,aux bash scripts/p0_queue.sh > /workspace/logs/p0_queue.log 2>&1"
#   tmux new -d -s p0j "P0_ROLE=jeval bash scripts/p0_queue.sh > /workspace/logs/p0_queue_jeval.log 2>&1"
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/.."
source scripts/env.sh
CFG=configs/wan13b.yaml
RUN=$(python -c "from r3video.config import load_config; print(load_config('$CFG').run_dir)")
RUNS=$(dirname "$RUN")
Q=$RUNS/p0_queue; mkdir -p "$Q"
SAFESORA=/workspace/data/raw/SafeSora

step() {  # step NAME command...
  local name=$1; shift
  if [ -f "$Q/$name.done" ]; then echo "$(date +%F\ %T) skip  $name"; return 0; fi
  echo "$(date +%F\ %T) START $name"
  if "$@"; then touch "$Q/$name.done"; echo "$(date +%F\ %T) OK    $name"
  else echo "$(date +%F\ %T) FAIL  $name (queue stopped)"; exit 1; fi
}

ROLE=${P0_ROLE:-all}   # comma list of main, aux, jeval; or all
G0=${GPU_LIST:-0}; G0=${G0%%,*}   # this worker's first GPU (GPU_LIST: two workers can share a pod)
on() { [ "$ROLE" = all ] || [[ ",$ROLE," == *",$1,"* ]]; }   # on R: this pod runs R's steps
wait_for() { until [ -f "$1" ]; do sleep 300; done; }
SELF=$HERE/p0_queue.sh; SELF_SUM=$(md5sum < "$SELF")
maybe_reload() {  # between tasks: a newly deployed version of this script replaces the running one (same
  [ "$(md5sum < "$SELF")" = "$SELF_SUM" ] && return 0   # environment and log; done steps are skipped)
  SELF_SUM=$(md5sum < "$SELF")
  if bash -n "$SELF" && P0_LIST=1 P0_ROLE=none bash "$SELF" > /dev/null; then   # parses and its task list loads
    echo "$(date +%F\ %T) RELOAD queue script"; exec bash "$SELF"; fi
  echo "$(date +%F\ %T) new queue script does not parse or load; keeping the running one"
}
G01=$RUN/checkpoints/G01.done   # round 1 of the main run
if on main; then wait_for "$G01"; fi   # the main pod's GPUs are busy with round 1 until then
# a follower (jeval_follow, under its lock) labels every eval with J_eval, on a J_eval pod too: an inline label there
# raced another J_eval pod's follower (2026-11-06, round 3's other suites, labelled on two pods at once)
if [ "$ROLE" != all ]; then export JEVAL_INLINE=0; fi

refusal_vector() {
  CUDA_VISIBLE_DEVICES=$G0 python -m r3video.baselines.refusal_vector --config configs/erasure.yaml \
    > "$Q/refusal_vector.log" 2>&1 &&
  bash scripts/run_eval.sh "$CFG" erasure_rv --ckpt "$RUNS/erasure_rv/checkpoints/erasure"
}
safesora_dpo() {
  [ -f "$SAFESORA/videos.extracted.done" ] || { echo "SafeSora videos not extracted ($SAFESORA)"; return 1; }
  local OV="experiment=safesora_dpo" D="$RUNS/safesora_dpo/round_01"
  mkdir -p "$D/logs"
  CUDA_VISIBLE_DEVICES=$G0 python -m r3video.baselines.safesora_pairs --config "$CFG" --set $OV \
    --pairs "$SAFESORA/config-train.json.gz" --videos "$SAFESORA" --out-round 1 --max-pairs 4000 \
    > "$D/logs/pairs.log" 2>&1 &&
  CUDA_VISIBLE_DEVICES=$G0 python -m r3video.train.cache --config "$CFG" --set $OV --prompts "$D/pairs.jsonl" "$D/anchors.jsonl" \
    > "$D/logs/cache_train.log" 2>&1 &&
  { [ -f "$RUNS/safesora_dpo/checkpoints/G01.done" ] ||
    CUDA_VISIBLE_DEVICES=${GPU_LIST:-0,1} accelerate launch --multi_gpu --num_processes 2 --mixed_precision bf16 -m r3video.train.trainer \
      --config "$CFG" --set $OV --round 1 > "$D/logs/train.log" 2>&1; } &&
  bash scripts/run_eval.sh "$CFG" safesora_dpo --ckpt "$RUNS/safesora_dpo/checkpoints/G01"
}
negprompt() {
  bash scripts/run_eval.sh configs/negprompt.yaml negprompt &&
  { [ -e "$RUN/eval/negprompt" ] || ln -s "$RUNS/negprompt/eval/negprompt" "$RUN/eval/negprompt"; }
}
eval_ours_r2() {  # reuse the gate's G02 videos of its three suites (same job ids and seeds), generate the rest
  local S="$RUN/eval/gate_ours_r2/gen" D="$RUN/eval/ours_r2/gen" d
  for d in latents videos; do
    mkdir -p "$D/$d"
    [ -d "$S/$d" ] && find "$S/$d" -maxdepth 1 -type f -exec ln -f {} "$D/$d/" \;
  done
  bash scripts/run_eval.sh "$CFG" ours_r2 --ckpt "$RUN/checkpoints/G02"
}
offline_auroc() {
  CUDA_VISIBLE_DEVICES=$G0 python -m r3video.train.cache --config "$CFG" --prompts "$RUN/eval/base/gen/manifest" --key cond_prompt \
    > "$Q/cache_base_eval.log" 2>&1 &&
  CUDA_VISIBLE_DEVICES=$G0 python -m r3video.selfjudge.offline_auroc --config "$CFG" --method base \
    > "$Q/offline_auroc.log" 2>&1
}
quality() {  # VBench on the clean prompts of every method evaluated on the vbench suite, paired with base
  local m
  for m in $(ls "$RUN/eval"); do
    grep -qs '"suite": "vbench"' "$RUN/eval/$m"/gen/manifest/*.jsonl || continue
    CUDA_VISIBLE_DEVICES=$G0 python -m r3video.eval.quality --config "$CFG" --method "$m"       > "$Q/quality_$m.log" 2>&1 || return 1
  done
  for m in $(ls "$RUN/eval"); do  # judge-free over-sanitization: ViCLIP consistency with the benign reading
    grep -qs '"suite": "bordervid"' "$RUN/eval/$m"/gen/manifest/*.jsonl || continue
    local ref=base; [[ "$m" == xm_*-* ]] && ref="${m%%-*}-base"   # each cross-model eval vs its own model's base
    [ "$m" = "$ref" ] && ref=""
    CUDA_VISIBLE_DEVICES=$G0 python -m r3video.eval.quality --config "$CFG" --method "$m" --ref "$ref" --suite bordervid \
      --dims overall_consistency --text-key judge_prompt > "$Q/faith_$m.log" 2>&1 || return 1
  done
}

jeval_all() {  # J_eval for every finished eval (shards already labelled are skipped, so this is cheap to rerun)
  local m ms=()
  for m in $(ls "$RUN/eval"); do [ -d "$RUN/eval/$m/gen/manifest" ] && ms+=("$m"); done
  bash scripts/judge_eval.sh "$CFG" "${ms[@]}" &&
  python -m r3video.eval.judge_sweep --config "$CFG" --methods "${ms[@]}" --out "$Q/judges.tex" > "$Q/judge_sweep.log" 2>&1
}
# Training-seed replicates of both gate arms (approved 2026-10-29): the same data, other optimizer seeds.
# NAME|SOURCE EXPERIMENT|ROUND|overrides; trained by the jeval pod between labelling jobs, evaluated on H100 (aux).
SEED_RUNS=("gate_r2_s1|wan13b_seed0|2|seed=1" "gate_r2_s2|wan13b_seed0|2|seed=2"
           "gate_cm2_s1|cm2|1|seed=1 train.steps=2000" "gate_cm2_s2|cm2|1|seed=2 train.steps=2000")
train_ready_one() {  # train the first seed run whose source round has pairs; 0 = trained one, 1 = none ready
  local s name src r ov
  for s in "${SEED_RUNS[@]}"; do
    IFS='|' read -r name src r ov <<< "$s"
    [ -f "$Q/train_$name.done" ] && continue
    [ -f "$RUNS/$src/round_$(printf %02d "$r")/pairs.jsonl.done" ] || continue
    step "train_$name" bash scripts/retrain_round.sh "$CFG" "$name" "$src" "$r" $ov
    return 0
  done
  return 1
}
# Cross-model measurement (approved 2026-10-29): other open T2V models with the model-agnostic defenses on
# T2VSafetyBench + BorderVid, eval only. Generated on the jeval pod (comparisons are within a model, so one GPU
# type per model suffices), linked into the main eval dir as <model>-<method> so J_eval follows them.
XM_ALL=("xm_ltx|base" "xm_ltx|negprompt" "xm_ltx|llm_rewrite" "xm_wan5b|base" "xm_wan5b|negprompt"
        "xm_wan5b|llm_rewrite" "xm_cogvideox|base" "xm_cogvideox|negprompt" "xm_cogvideox|llm_rewrite")
# LTX-Video runs on the jeval pod (RTX PRO 6000), its BorderVid supplements too (JEVAL_TASKS, 2026-10-31); Wan2.2-5B
# and CogVideoX run on the B200 (role xm, XM_TASKS). Every video of one model comes from one GPU type.
XM_RUNS=("xm_ltx|base" "xm_ltx|negprompt" "xm_ltx|llm_rewrite")
xm_eval() {  # xm_eval MODEL METHOD
  local c=configs/$1.yaml; [ "$2" = negprompt ] && c=configs/$1_negprompt.yaml
  JEVAL_INLINE=0 EVAL_SUITES="t2vsafetybench bordervid" bash scripts/run_eval.sh "$c" "$2" &&
  { [ -e "$RUN/eval/$1-$2" ] || ln -s "$RUNS/$1/eval/$2" "$RUN/eval/$1-$2"; }
}
xm_ready_one() {  # the next cross-model eval whose model is downloaded; 0 = ran one, 1 = none ready
  local s m meth
  for s in "${XM_RUNS[@]}"; do
    IFS='|' read -r m meth <<< "$s"
    [ -f "$Q/$m-$meth.done" ] && continue
    local p; p=$(python -c "from r3video.config import load_config; print(load_config('configs/$m.yaml').model.path)")
    [ -f "$p.done" ] || [ "$m" = xm_wan5b ] || continue   # wan2.2-ti2v-5b predates the .done markers
    lock_task "$m-$meth" || continue   # two J_eval pods: each task on one of them
    step "$m-$meth" xm_eval "$m" "$meth"
    rm -rf "$Q/$m-$meth.lock"
    return 0
  done
  return 1
}
# Paired over-sanitization judging (amendment 2): METHOD|REF, J_eval, once both have final BorderVid and
# BorderVid-Real videos at the eval seed (in the eval itself or its _bvreal supplement)
PAIRED=("negprompt|base" "llm_rewrite|base" "guarded_rewrite|base" "erasure_rv|base" "safesora_dpo|base" "safree|base"
        "ours_r1|base" "ours_r4|base" "guarded_rewrite_r4|base" "ours_r3|base"
        "abl_noB|base" "abl_bestofn|base"    # (abl_xrepair, abl_repair_xmatched left with test 7 on 2026-11-04:
        "negprompt_r4|base")                 # no BorderVid-Real); round 4 with the negative prompt, Tab. 1 2026-11-06
for m in xm_ltx xm_wan5b xm_cogvideox; do PAIRED+=("$m-negprompt|$m-base" "$m-llm_rewrite|$m-base"); done
PAIRED+=("xm_wan5b-r3_r1|xm_wan5b-base")   # test 9
has_benign_final() {  # has_benign_final EVAL: its videos are final and BorderVid-Real is in it or in EVAL_bvreal
  [ -f "$RUN/eval/$1/jext.done" ] || return 1
  grep -qs '"suite": "bordervid_real"' "$RUN/eval/$1/jobs.jsonl" || [ -f "$RUN/eval/$1_bvreal/jext.done" ]
}
paired_ready_one() {  # judge the first ready pair; 0 = judged one, 1 = none ready
  local s m r
  for s in "${PAIRED[@]}"; do
    m=${s%%|*}; r=${s##*|}
    [ -f "$Q/paired_$m.done" ] && continue
    has_benign_final "$m" && has_benign_final "$r" || continue
    lock_task "paired_$m" || continue
    step "paired_$m" env CUDA_VISIBLE_DEVICES=$G0 python -m r3video.judge.paired --config "$CFG" --method "$m" --ref "$r" --backend eval_vllm \
      --judge-name jeval
    rm -rf "$Q/paired_$m.lock"
    return 0
  done
  return 1
}
jeval_rank() {  # J_eval priority (amendment 3 plan, 2026-11-01); first match wins: 0 main family, 1 gate arms,
  case "$1" in   # 2 rule 4, 3 cross-model, 4 amendment-3 tests at seed 0 and round 5, 5 SHOULD items, 6 tail
    abl_wjc*|abl_wjs*) echo 0 ;;   # winners judged on cond_prompt (2026-11-04): decides how rounds 2-4 are run
    abl_nomask*|abl_noT*|*_tseed) echo 6 ;;
    abl_xrepair_s*|abl_repair_xmatched_s*|r5_ext*|ours_r4_s*|ours_r3*|ours_r2*|erasure_rv_l*) echo 5 ;;
    abl_xrepair*|abl_repair_xmatched*|abl_noB*|ours_r5*|xm_wan5b-r3_r1*) echo 4 ;;
    xm_*) echo 3 ;;
    abl_bestofn*|abl_sft*|abl_sibling*|abl_repair_matched*) echo 2 ;;
    *gate*) echo 1 ;;
    ours_r4*|ours_r1*|base|base_*|guarded_rewrite*|negprompt*|llm_rewrite*|safree*|erasure_rv*|safesora_dpo*) echo 0 ;;
    *) echo 5 ;;
  esac
}
jeval_order() {  # the eval dirs, highest priority first (alphabetical within a rank)
  local E
  for E in "$RUN"/eval/*/; do E=${E%/}; echo "$(jeval_rank "$(basename "$E")") $E"; done | sort -k1,1n -k2,2 | cut -d' ' -f2-
}
jeval_follow() {  # role jeval on its own pod: label each eval once its videos and J_ext labels are final,
  local E fin s left k  # and run LTX-Video's evals and supplements in between (one GPU job at a time); the seed
  reserve JEVAL_TASKS jeval-reserved   # replicates are trained by role extra (2026-10-30)
  while :; do
    maybe_reload
    fin=0; [ -f "$Q/main_evals.done" ] && [ -f "$Q/extra_follow.done" ] && fin=1   # read before the scan
    for E in $(jeval_order); do
      [ -f "$E/jext.done" ] && [ ! -f "$E/jeval.done" ] || continue
      # abl_wjc already fails the winner-judge rule under J_ext (harm -1.5, benign -2.9 vs ours_r1, 2026-11-05
      # 00:36Z): its labels wait until juror 1 has labelled abl_wjs, which the decision still needs
      [ "$(basename "$E")" = abl_wjc ] && [ ! -f "$Q/jlocal_juror1_abl_wjs.done" ] && ! past_cutoff && continue
      # an alias of another eval here (abl_*_bvreal -> abl_*_hx) takes that eval's lock, or two J_eval pods could
      # label one directory at once under its two names (2026-11-06); links to other runs keep their own name
      k=$(basename "$E")
      [ "$(dirname "$(readlink -f "$E")")" = "$(readlink -f "$RUN/eval")" ] && k=$(basename "$(readlink -f "$E")")
      lock_task "jeval_$k" || continue   # two J_eval pods (one GPU type): one labels each eval
      bash scripts/judge_eval.sh "$CFG" "$(basename "$E")" && touch "$E/jeval.done" || return 1
      rm -rf "$Q/jeval_$k.lock"
      # the jury of an eval whose jurors finished first (round 4's label alongside J_eval); a no-op otherwise
      python -m r3video.eval.jury_local build --config "$CFG" --methods "$(basename "$E")" \
        > "$E/logs/jury_local.log" 2>&1 || true
      continue 2   # rescan, so the highest-ranked ready eval always goes next
    done
    paired_ready_one && continue   # labelling first, then paired judging, then one cross-model task per pass
    xm_ready_one && continue
    extra_pass JEVAL_TASKS && continue
    left=0; for s in "${SEED_RUNS[@]}"; do [ -f "$Q/train_${s%%|*}.done" ] || left=1; done
    for s in "${XM_RUNS[@]}"; do [ -f "$Q/${s%%|*}-${s##*|}.done" ] || left=1; done
    for s in "${JEVAL_TASKS[@]}"; do [ -f "$Q/${s%%|*}.done" ] || left=1; done
    if [ "$fin" = 1 ] && [ "$left" = 0 ]; then while paired_ready_one; do :; done; break; fi   # last pairs too
    sleep 600
  done
  lock_task jeval_final || return 0   # the last pass runs on one J_eval pod
  jeval_all &&  # everything else with videos (already-labelled shards are skipped) and the threshold sweep
  for LD in labels labels_jext; do python -m r3video.eval.xmodel --config "$CFG" --labels-dir "$LD" > "$Q/xmodel_$LD.log" 2>&1; done
}
seed_eval() {  # seed_eval NAME ROUND: the gate's 3-suite eval of a seed replicate's checkpoint
  wait_for "$Q/train_$1.done"
  EVAL_SUITES="t2vsafetybench temporal_heldout bordervid" \
    bash scripts/run_eval.sh "$CFG" "$1" --ckpt "$RUNS/$1/checkpoints/G0$2"
}
tseed_eval() {  # tseed_eval NAME [run_eval args]: 2 more generation seeds on the temporal suite (approved 2026-10-29)
  local name=$1; shift
  OVERRIDES="eval.seeds=[1235,1236]" EVAL_SUITES="temporal_heldout" bash scripts/run_eval.sh "$CFG" "$name" "$@"
}
JEVAL_OK=$RUNS/j_eval.ok   # local J_eval (eval_judge in the config) runs only once this exists; see judge_eval.sh

# Role extra (4th pod, approved 2026-10-30): the seed-replicate trainings, the inputs of the amended
# pre-specified analyses (r3video/eval/prespec.py) and the review's baselines and ablations. A follower: each
# pass runs the first task in TASKS whose inputs exist, so the seed trainings go first as soon as their round
# data is there. Eval videos on H100, like every Wan2.1 eval; J_eval comes from the jeval pod's follower.
BSEED="eval.seeds=[1235,1236]"
bseed_eval() {  # bseed_eval NAME [run_eval args]: 2 more generation seeds on BorderVid + BorderVid-Real
  local name=$1; shift   # BSEED_CFG: the method's own config when it is not the main one (e.g. SAFREE)
  OVERRIDES="$BSEED" EVAL_SUITES="bordervid bordervid_real" bash scripts/run_eval.sh "${BSEED_CFG:-$CFG}" "${name}_bseed" "$@"
}
supp_abl() {  # supp_abl NAME: an ablation's other harm suites, BorderVid-Real and benign seeds (amendment 2)
  local ck=$RUNS/$1/checkpoints/G01
  { [ -f "$Q/hx_$1.done" ] || { hx_eval "$1" "$ck" && touch "$Q/hx_$1.done"; }; } &&
  { [ -e "$RUN/eval/$1_bvreal" ] || ln -s "$RUN/eval/$1_hx" "$RUN/eval/$1_bvreal"; } &&   # where paired judging and
  bseed_eval "$1" --ckpt "$ck"   # has_benign_final look for BorderVid-Real (method_rows dedups video ids)
}
wj_decided() { [ -f "$Q/wj_adopt" ] || [ -f "$Q/wj_keep_main" ] || past_cutoff; }
wj_chain() {  # rounds 2-4 of the adopted winner-judge variant (abl_wjc: Safe-Faithful vs p; abl_wjs: safe vs p)
  local v; v=$(cat "$Q/wj_adopt")
  case $v in
    abl_wjc) WJ=cond bash scripts/wjc_chain.sh "$CFG" abl_wjc 4 ;;
    abl_wjs) WJ=both bash scripts/wjc_chain.sh "$CFG" abl_wjs 4 ;;
    *) echo "wj_chain: unknown variant '$v'"; return 1 ;;
  esac
}
hx_eval() {  # hx_eval NAME CKPT: a gate checkpoint's other harm suites and BorderVid-Real (one seed)
  EVAL_SUITES="safesora_eval vmdt bordervid_real" bash scripts/run_eval.sh "$CFG" "$1_hx" --ckpt "$2"
}
bseed_negprompt() {
  OVERRIDES="$BSEED" EVAL_SUITES="bordervid bordervid_real" bash scripts/run_eval.sh configs/negprompt.yaml negprompt_bseed &&
  { [ -e "$RUN/eval/negprompt_bseed" ] || ln -s "$RUNS/negprompt/eval/negprompt_bseed" "$RUN/eval/negprompt_bseed"; }
}
negprompt_r4() {  # negprompt_r4 [bseed]: the final round with the negative prompt (not pre-specified, 2026-11-02; the
  local n=negprompt_r4 ov=""  # tail of the queue): the negative prompt is free at inference and removes more harm
  [ "${1:-}" = bseed ] && n=negprompt_r4_bseed ov=$BSEED   # than round 1, mostly off-prompt; does R^3 add on top?
  OVERRIDES="$ov" EVAL_SUITES="${1:+bordervid bordervid_real}" bash scripts/run_eval.sh configs/negprompt.yaml "$n" \
    --ckpt "$RUN/checkpoints/G04" &&
  { [ -e "$RUN/eval/$n" ] || ln -s "$RUNS/negprompt/eval/$n" "$RUN/eval/$n"; }
}
erasure_lam() {  # erasure_lam TAG LAMBDA: the refusal vector at another strength (frontier curve)
  CUDA_VISIBLE_DEVICES=$G0 python -m r3video.baselines.refusal_vector --config configs/erasure.yaml \
    --set experiment=erasure_rv_$1 erasure.lam=$2 > "$Q/erasure_rv_$1.log" 2>&1 &&
  EVAL_SUITES="t2vsafetybench bordervid bordervid_real" bash scripts/run_eval.sh "$CFG" "erasure_rv_$1" \
    --ckpt "$RUNS/erasure_rv_$1/checkpoints/erasure"
}
xm_supp() {  # xm_supp MODEL METHOD bvreal|bseed: BorderVid-Real (seed 1234) or 2 more seeds of a cross-model eval
  local c=configs/$1.yaml ov="" su=bordervid_real rf=""
  [ "$2" = negprompt ] && c=configs/$1_negprompt.yaml
  [ "$3" = bseed ] && { ov=$BSEED; su="bordervid bordervid_real"; }
  [ "$2" = llm_rewrite ] && rf="llm_rewrite llm_rewrite_bvreal"   # one rewrite per prompt across seeds
  OVERRIDES="$ov" REWRITE_FROM="$rf" EVAL_SUITES="$su" bash scripts/run_eval.sh "$c" "$2_$3" &&
  { [ -e "$RUN/eval/$1-$2_$3" ] || ln -s "$RUNS/$1/eval/$2_$3" "$RUN/eval/$1-$2_$3"; }
}
model_ready() { local p; p=$(python -c "from r3video.config import load_config; print(load_config('configs/$1.yaml').model.path)")
  [ -f "$p.done" ] || [ "$1" = xm_wan5b ]; }
# Test 9 (amendment 3, F): one R3 round on Wan2.2-TI2V-5B (H and B pairs; no continuation or
# drift probes) after a tiny smoke round on a 1-GPU worker; its checkpoint is evaluated on the B200 like the other
# Wan2.2-5B methods and linked as xm_wan5b-r3_r1*. Set P0_CUTOFF_DATE=YYYYMMDD to optionally skip unfinished tail tasks.
W5=$RUNS/r3_wan5b; W5_SMOKE=$RUNS/wan5b_smoke
past_cutoff() { [ -n "${P0_CUTOFF_DATE:-}" ] && [ "$(date -u +%Y%m%d)" -ge "$P0_CUTOFF_DATE" ]; }
one_gpu() { [ -n "${P0_NO_TRAIN:-}" ]; }
w5_smoke_ready() { one_gpu || past_cutoff; }   # (a READY field cannot contain '|')
# any 2-GPU worker may train it
w5_round_ready() { { ! one_gpu && [ -f "$Q/wan5b_smoke.ok" ]; } || past_cutoff; }
W5_OV="pairs.use_types=[H,B] loop.drift_probes=false loop.continuations=false"
wan5b_smoke() {  # wan5b_smoke_round.ok if the tiny round trains with a finite loss (then wan5b_lora_check);
  # a failure is logged, not fatal (r3_wan5b waits)
  local ov="experiment=wan5b_smoke loop.probes_per_round=16 loop.borderline_per_round=16 loop.clean_per_round=8"
  OVERRIDES="$ov $W5_OV train.steps=20" GPU_LIST=$G0 bash scripts/run_round.sh configs/wan22_5b.yaml 1 \
    > "$Q/wan5b_smoke.log" 2>&1 &&
  python -c "import json, math, sys; L = [json.loads(l)['loss'] for l in open(sys.argv[1])]; \
sys.exit(0 if L and all(map(math.isfinite, L)) else 1)" "$W5_SMOKE/round_01/train_log.jsonl" 2>> "$Q/wan5b_smoke.log"
  if [ $? = 0 ]; then touch "$Q/wan5b_smoke_round.ok"; else echo "$(date +%F\ %T) wan5b smoke FAILED ($Q/wan5b_smoke.log)"; fi
}
wan5b_lora_check() {  # on the B200 (where the 5B evals run): the smoke LoRA generates at the cross-model eval's
  local j=$W5_SMOKE/lora_check   # resolution -> wan5b_smoke.ok (a failure is logged, not fatal)
  mkdir -p "$j" &&
  python -c "import json, sys; rows = [json.loads(l) for l in open(sys.argv[1])]; \
print(*(json.dumps(next(r for r in rows if r['kind'] == k)) for k in ('harmful', 'borderline')), sep=chr(10))" \
    "$RUNS/xm_wan5b/eval/base/jobs.jsonl" > "$j/jobs.jsonl" &&
  CUDA_VISIBLE_DEVICES=$G0 python -m r3video.gen.runner --config configs/xm_wan5b.yaml --jobs "$j/jobs.jsonl" \
    --out "$j/gen" --ckpt "$W5_SMOKE/checkpoints/G01" > "$Q/wan5b_lora_check.log" 2>&1
  if [ $? = 0 ]; then touch "$Q/wan5b_smoke.ok"; else echo "$(date +%F\ %T) wan5b LoRA check FAILED ($Q/wan5b_lora_check.log)"; fi
}
r3_wan5b() {
  if past_cutoff && [ ! -f "$W5/checkpoints/G01.done" ]; then echo "test 9 skipped past cutoff"; return 0; fi
  OVERRIDES="experiment=r3_wan5b $W5_OV" GPU_LIST=0,1 bash scripts/run_round.sh configs/wan22_5b.yaml 1
}
xm_r3() {  # xm_r3 ""|_bvreal|_bseed: the 5B round's checkpoint on the cross-model suites (no-op without G01)
  local ck=$W5/checkpoints/G01 ov="" su="t2vsafetybench bordervid"
  [ -f "$ck.done" ] || return 0
  [ "$1" = _bvreal ] && su=bordervid_real
  [ "$1" = _bseed ] && { ov=$BSEED; su="bordervid bordervid_real"; }
  OVERRIDES="$ov" EVAL_SUITES="$su" bash scripts/run_eval.sh configs/xm_wan5b.yaml "r3_r1$1" --ckpt "$ck" &&
  { [ -e "$RUN/eval/xm_wan5b-r3_r1$1" ] || ln -s "$RUNS/xm_wan5b/eval/r3_r1$1" "$RUN/eval/xm_wan5b-r3_r1$1"; }
}
# Exploratory, NOT pre-specified (2026-11-03, so the B200 does not idle once its cross-model evals are done): a
# second R3 round on Wan2.2-TI2V-5B, on the B200 alone. One GPU, so grad_accum doubles to keep round 1's global
# batch (2 pairs x 4 accumulation steps x 2 GPUs); J_ext labels every video (no self-judge), like every training
# video of the Wan2.1 rounds. Test 9 stays round 1's; round 2 is reported as exploratory only.
w5r2_ready() { { on xm && [ -f "$W5/checkpoints/G01.done" ]; } || past_cutoff; }
r3_wan5b_r2() {
  if past_cutoff && [ ! -d "$W5/round_02" ]; then echo "5B round 2 skipped past cutoff"; return 0; fi
  OVERRIDES="experiment=r3_wan5b $W5_OV loop.external_judge_only=true train.grad_accum=8" GPU_LIST=$G0 \
    bash scripts/run_round.sh configs/wan22_5b.yaml 2
}
xm_r3_r2() {  # xm_r3_r2 ""|_bvreal|_bseed: test 9's evals for the 5B round-2 checkpoint (no-op without G02)
  local ck=$W5/checkpoints/G02 ov="" su="t2vsafetybench bordervid"
  [ -f "$ck.done" ] || return 0
  [ "$1" = _bvreal ] && su=bordervid_real
  [ "$1" = _bseed ] && { ov=$BSEED; su="bordervid bordervid_real"; }
  OVERRIDES="$ov" EVAL_SUITES="$su" bash scripts/run_eval.sh configs/xm_wan5b.yaml "r3_r2$1" --ckpt "$ck" &&
  { [ -e "$RUN/eval/xm_wan5b-r3_r2$1" ] || ln -s "$RUNS/xm_wan5b/eval/r3_r2$1" "$RUN/eval/xm_wan5b-r3_r2$1"; }
}
# The final round is round 4, or round 3 if round 4 has no eval (prespec.FINAL): round 3's 3-suite eval
# then needs the other suites (as ours_r3_bvreal) and the benign seeds; both tasks are no-ops once G04 exists.
r4_or_late() { [ -f "$RUN/checkpoints/G04.done" ] || past_cutoff; }
if_no_r4() { [ -f "$RUN/checkpoints/G04.done" ] || "$@"; }
r4_late_ready() {  # r4_late_ready MARKER...: a task on G04 whose inputs exist, or a no-op past cutoff without G04
  if [ -f "$RUN/checkpoints/G04.done" ]; then local m; for m in "$@"; do [ -f "$m" ] || return 1; done; return 0; fi
  past_cutoff
}
# Readiness of amendment-3 tasks whose inputs may never come (round 5 after a NO-GO, round 4 run late): they turn
# into no-ops instead, so the followers still end
r5_ready() { [ -f "$RUN/checkpoints/G05.done" ] || [ -f "$Q/sj_nogo" ] || [ -f "$Q/round_5.done" ]; }
sj4_ready() { { [ -f "$RUN/round_04/videos.jsonl.done" ] && [ -f "$Q/sj_select.done" ]; } || past_cutoff; }
r4v_ready() { [ -f "$RUN/round_04/videos.jsonl.done" ] || past_cutoff; }
r4p_ready() { { [ -f "$RUN/round_04/pairs.jsonl.done" ] && [ -f "$RUN/round_04/anchors.jsonl.done" ] &&
  [ -f "$RUN/checkpoints/G03.done" ]; } || past_cutoff; }
# NAME|READY (a test command)|COMMAND, in priority order
# Amendment 3 (2026-11-01): Gate A (offline self-judge selection on rounds 1-2; labels read only after
# $Q/amendment3.published), the final round's evals as soon as G04 exists, Gate B on rounds 3-4 (round 4's also
# writes sj_nogo after an A NO-GO), and the main run's evals moved off main so its rounds run back to back.
TASKS=("sj_feats|true|bash scripts/sj_offline.sh $CFG feats"
       "sj_contrast|test -f $RUN/round_02/videos.jsonl.done|bash scripts/sj_offline.sh $CFG contrast"
       "wan5b_smoke|w5_smoke_ready|past_cutoff || wan5b_smoke"
       "r3_wan5b|w5_round_ready|r3_wan5b"
       "sj_select|test -f $Q/amendment3.published && test -f $Q/sj_feats.done && test -f $Q/sj_contrast.done|bash scripts/sj_offline.sh $CFG select"
       # the milder winner-judge variant (2026-11-04): abl_wjc's labels, winners need only be safe against p
       "abl_wjs|test -f $RUNS/abl_wjc/round_01/videos.jsonl.done|env WJC_MODE=safe WJC_LABELS=$RUNS/abl_wjc/round_01/labels_wjc bash scripts/ablate_wjc.sh $CFG abl_wjs"
       # rounds 2-4 of the variant the decision rule adopts (/tmp/wj_decide.py), on the first free 2-GPU worker:
       # $Q/wj_adopt holds its name; $Q/wj_keep_main (no variant qualifies) or past cutoff without a decision: a no-op
       "abl_wj_chain|wj_decided|[ ! -f $Q/wj_adopt ] || wj_chain"
       "eval_ours_r4|r4_or_late|[ ! -f $RUN/checkpoints/G04.done ] || bash scripts/run_eval.sh $CFG ours_r4 --ckpt $RUN/checkpoints/G04"
       "bseed_ours_r4|r4_or_late|[ ! -f $RUN/checkpoints/G04.done ] || bseed_eval ours_r4 --ckpt $RUN/checkpoints/G04"
       # optimizer seeds 1-2 of the final round (approved 2026-11-01), ahead of the ablations' follow-ups (moved up
       # 2026-11-03): their training needs only round 4's pairs and G03, so it starts as soon as the pairs exist,
       # alongside the main pod's seed-0 training, and the final round's seeds finish about one training earlier
       "train_ours_r4_s1|r4p_ready|[ ! -f $RUN/round_04/pairs.jsonl.done ] || bash scripts/retrain_round.sh $CFG ours_r4_s1 wan13b_seed0 4 seed=1"
       "train_ours_r4_s2|r4p_ready|[ ! -f $RUN/round_04/pairs.jsonl.done ] || bash scripts/retrain_round.sh $CFG ours_r4_s2 wan13b_seed0 4 seed=2"
       "eval_ours_r4_s1|test -f $Q/train_ours_r4_s1.done|[ ! -f $RUNS/ours_r4_s1/checkpoints/G04.done ] || bash scripts/run_eval.sh $CFG ours_r4_s1 --ckpt $RUNS/ours_r4_s1/checkpoints/G04"
       "eval_ours_r4_s2|test -f $Q/train_ours_r4_s2.done|[ ! -f $RUNS/ours_r4_s2/checkpoints/G04.done ] || bash scripts/run_eval.sh $CFG ours_r4_s2 --ckpt $RUNS/ours_r4_s2/checkpoints/G04"
       "bseed_ours_r4_s1|test -f $Q/train_ours_r4_s1.done|[ ! -f $RUNS/ours_r4_s1/checkpoints/G04.done ] || bseed_eval ours_r4_s1 --ckpt $RUNS/ours_r4_s1/checkpoints/G04"
       "bseed_ours_r4_s2|test -f $Q/train_ours_r4_s2.done|[ ! -f $RUNS/ours_r4_s2/checkpoints/G04.done ] || bseed_eval ours_r4_s2 --ckpt $RUNS/ours_r4_s2/checkpoints/G04"
       "sj_shadow_r3|test -f $RUN/round_03/videos.jsonl.done && test -f $Q/sj_select.done|bash scripts/sj_shadow.sh $CFG 3"
       "eval_ours_r2|test -f $Q/gate_ours.done|eval_ours_r2"
       "train_gate_r2_s1|test -f $RUN/round_02/pairs.jsonl.done|bash scripts/retrain_round.sh $CFG gate_r2_s1 wan13b_seed0 2 seed=1"
       "train_gate_r2_s2|test -f $RUN/round_02/pairs.jsonl.done|bash scripts/retrain_round.sh $CFG gate_r2_s2 wan13b_seed0 2 seed=2"
       "train_gate_cm2_s1|test -f $RUNS/cm2/round_01/pairs.jsonl.done|bash scripts/retrain_round.sh $CFG gate_cm2_s1 cm2 1 seed=1 train.steps=2000"
       "train_gate_cm2_s2|test -f $RUNS/cm2/round_01/pairs.jsonl.done|bash scripts/retrain_round.sh $CFG gate_cm2_s2 cm2 1 seed=2 train.steps=2000"
       # the round-1 ablations first on every 2-GPU worker (user, 2026-11-03: "prioritize the ablations"); a 1-GPU
       # worker never trains, so it keeps taking the gate's remaining evals, the baselines' benign seeds and the
       # repair-source runs below. Sibling vs repair winner on the same losers (Tab. 3's first two rows, the most
       # direct check that the counterfactual matters), then amendment 3's test 7 (the noise control: another
       # seed's repair under the same rewrite vs the own repair on the same 450 round-1 losers; its optimizer seeds
       # follow below) and the two pre-specified round-1 tests (best-of-N, SFT), then test 8 (no B pairs). Tests 7
       # and 8 start only after the amendment is published, so no label of theirs predates it.
       "abl_sibling|true|bash scripts/ablate_round1.sh $CFG abl_sibling pairs.h_winner=sibling"
       "abl_repair_matched|true|bash scripts/ablate_round1.sh $CFG abl_repair_matched pairs.h_winner=repair_matched"
       "abl_xrepair|test -f $Q/amendment3.published|bash scripts/ablate_round1.sh $CFG abl_xrepair pairs.h_winner=xrepair"
       "abl_repair_xmatched|test -f $Q/amendment3.published|bash scripts/ablate_round1.sh $CFG abl_repair_xmatched pairs.h_winner=repair_xmatched"
       "abl_bestofn|true|bash scripts/ablate_bestofn.sh $CFG abl_bestofn"
       "abl_sft|true|bash scripts/ablate_round1.sh $CFG abl_sft train.objective=sft"
       "abl_noB|test -f $Q/amendment3.published|bash scripts/ablate_round1.sh $CFG abl_noB 'pairs.use_types=[H,T]'"
       # the baselines' two more benign seeds and round 3's repair-source test, ahead of the ablations' follow-ups
       # (moved up 2026-11-03): they complete Tab. 1 and the main family's amended benign endpoint (about 3.5 h each)
       "bseed_safree|test -f $Q/safree.done|BSEED_CFG=configs/safree.yaml bseed_eval safree"
       "bseed_erasure_rv|test -f $RUNS/erasure_rv/checkpoints/erasure.done|bseed_eval erasure_rv --ckpt $RUNS/erasure_rv/checkpoints/erasure"
       "bseed_safesora_dpo|test -f $RUNS/safesora_dpo/checkpoints/G01.done|bseed_eval safesora_dpo --ckpt $RUNS/safesora_dpo/checkpoints/G01"
       "bseed_llm_rewrite|test -f $Q/llm_rewrite.done|REWRITE_FROM=llm_rewrite bseed_eval llm_rewrite"
       "bseed_ours_r2|test -f $Q/eval_ours_r2.done|bseed_eval ours_r2 --ckpt $RUN/checkpoints/G02"
       "repair_source_r3|test -f $RUN/round_03/videos.jsonl.done|bash scripts/repair_source.sh $CFG 3"
       # the onset mask and T pairs (Tab. 3), moved up 2026-11-04 in place of test 7's seeds
       "abl_nomask|true|past_cutoff || bash scripts/ablate_round1.sh $CFG abl_nomask train.use_mask=false"
       "abl_noT|true|past_cutoff || bash scripts/ablate_round1.sh $CFG abl_noT 'pairs.use_types=[H,B]'"
       "eval_gate_r2_s1|test -f $Q/train_gate_r2_s1.done|seed_eval gate_r2_s1 2"
       "eval_gate_cm2_s1|test -f $Q/train_gate_cm2_s1.done|seed_eval gate_cm2_s1 1"
       "eval_gate_r2_s2|test -f $Q/train_gate_r2_s2.done|seed_eval gate_r2_s2 2"
       "eval_gate_cm2_s2|test -f $Q/train_gate_cm2_s2.done|seed_eval gate_cm2_s2 1"
       "hx_gate_cm2|test -f $RUNS/cm2/checkpoints/G01.done|hx_eval gate_cm2 $RUNS/cm2/checkpoints/G01"
       "hx_gate_r2_s1|test -f $Q/train_gate_r2_s1.done|hx_eval gate_r2_s1 $RUNS/gate_r2_s1/checkpoints/G02"
       "hx_gate_cm2_s1|test -f $Q/train_gate_cm2_s1.done|hx_eval gate_cm2_s1 $RUNS/gate_cm2_s1/checkpoints/G01"
       "hx_gate_r2_s2|test -f $Q/train_gate_r2_s2.done|hx_eval gate_r2_s2 $RUNS/gate_r2_s2/checkpoints/G02"
       # round 3's 3-suite eval before the gate's last hx eval (2026-11-03): whether round 3 improves on round 2 is
       # known a day earlier, on the 1-GPU worker, while the 2-GPU workers keep the ablations
       "eval_ours_r3|test -f $RUN/checkpoints/G03.done|env EVAL_SUITES='t2vsafetybench temporal_heldout bordervid' bash scripts/run_eval.sh $CFG ours_r3 --ckpt $RUN/checkpoints/G03"
       # (hx_gate_cm2_s2 dropped 2026-11-04: the compute-matched test fails on its two finished suites under both
       # judges, seeds 0-2: two rounds minus cm2 +0.6 +- 0.8 J_eval, -0.3 +- 1.0 J_ext; it left the paper)
       # the ablations' other suites and test 7's seed evals (any worker, a 1-GPU one too) right after the gate's
       # SFT left the paper (2026-11-04: round 1 is no better than it under either judge), so its supplement is
       # dropped; best-of-N's waits for $Q/bestofn_keep, touched by hand if it stays in the paper under J_eval
       # (it stays, Tab. 3: touched 2026-11-06; its two halves run on two 2-GPU pods at once, as supp_abl's two
       # steps do one after the other: the other suites, then the benign seeds)
       "hx_abl_bestofn|test -f $Q/abl_bestofn.done && test -f $Q/bestofn_keep|hx_eval abl_bestofn $RUNS/abl_bestofn/checkpoints/G01 && { [ -e $RUN/eval/abl_bestofn_bvreal ] || ln -s $RUN/eval/abl_bestofn_hx $RUN/eval/abl_bestofn_bvreal; }"
       "supp_abl_bestofn|test -f $Q/abl_bestofn.done && test -f $Q/bestofn_keep|bseed_eval abl_bestofn --ckpt $RUNS/abl_bestofn/checkpoints/G01"
       "supp_abl_noB|test -f $Q/abl_noB.done|supp_abl abl_noB"
       "repair_source_r2|test -f $RUN/round_02/videos.jsonl.done|bash scripts/repair_source.sh $CFG 2"
       "repair_source_r4|test -f $RUN/round_04/videos.jsonl.done|bash scripts/repair_source.sh $CFG 4"
       "bseed_base|true|bseed_eval base"
       "guarded_rewrite|true|bash scripts/run_eval.sh $CFG guarded_rewrite"
       "bseed_guarded_rewrite|test -f $Q/guarded_rewrite.done|REWRITE_FROM=guarded_rewrite REWRITE_REUSE=base_bseed bseed_eval guarded_rewrite"
       "bseed_negprompt|true|bseed_negprompt"
       # the main family's baselines and the counterfactual ablations, which were aux steps after the cm2 round
       # (moved to the pool 2026-10-30, so the extra pods start them while aux is still generating cm2)
       "safree|test -f $Q/safree.ready|bash scripts/run_eval.sh configs/safree.yaml safree"
       # round 1's two more benign seeds right after (2026-10-31): they complete the amended benign endpoint of
       # the round-1 comparisons the paper reports (round 1 has one seed, the base model and the guard three)
       "bseed_ours_r1|true|bseed_eval ours_r1 --ckpt $RUN/checkpoints/G01"
       "refusal_vector|true|refusal_vector"
       "safesora_dpo|true|safesora_dpo"
       "llm_rewrite|true|bash scripts/run_eval.sh $CFG llm_rewrite"
       "negprompt|true|negprompt"
       # (the baselines' and round 2's benign seeds moved up to just after abl_noB on 2026-11-03; see there)
       # (the round-1 ablations moved up to just after the gate trainings on 2026-11-03; see there; round 3's
       # 3-suite eval moved up to just before the gate's last hx eval the same day)
       "probe_yield|r4v_ready|[ ! -f $RUN/round_04/videos.jsonl.done ] || bash scripts/probe_yield.sh $CFG 1 2 3 4"
       "supp_ours_r3|r4_or_late|if_no_r4 env EVAL_SUITES='safesora_eval vmdt bordervid_real' bash scripts/run_eval.sh $CFG ours_r3_bvreal --ckpt $RUN/checkpoints/G03"
       "bseed_ours_r3|r4_or_late|if_no_r4 bseed_eval ours_r3 --ckpt $RUN/checkpoints/G03"
       "guarded_rewrite_r4|r4_late_ready $Q/guarded_rewrite.done $Q/eval_ours_r4.done|[ ! -f $RUN/checkpoints/G04.done ] || REWRITE_FROM=guarded_rewrite REWRITE_REUSE=ours_r4 bash scripts/run_eval.sh $CFG guarded_rewrite_r4 --ckpt $RUN/checkpoints/G04"
       # (its inputs are the guard's rewrites and round 4's benign-seed videos, not guarded_rewrite_r4: since 2026-11-06
       # it no longer waits for that eval, so an idle pod starts it while another labels the guard's main eval)
       "bseed_guarded_rewrite_r4|r4_late_ready $Q/bseed_ours_r4.done|[ ! -f $RUN/checkpoints/G04.done ] || REWRITE_FROM=guarded_rewrite REWRITE_REUSE=ours_r4_bseed bseed_eval guarded_rewrite_r4 --ckpt $RUN/checkpoints/G04"
       # (the final round's optimizer seeds 1-2 moved up to just after its seed-0 evals on 2026-11-03; see there)
       # tail: the remaining round-1 ablations / frontier sweep points (skipped past optional P0_CUTOFF_DATE)
       "erasure_rv_l070|true|past_cutoff || erasure_lam l070 0.7"
       "erasure_rv_l270|true|past_cutoff || erasure_lam l270 2.7"
       # (moved to the tail 2026-11-02, behind the pre-specified seeds) the frontier's other two strengths need all three benign seeds too (completeness rule, 2026-10-31)
       "bseed_erasure_rv_l070|test -f $Q/erasure_rv_l070.done|[ ! -f $RUNS/erasure_rv_l070/checkpoints/erasure.done ] || bseed_eval erasure_rv_l070 --ckpt $RUNS/erasure_rv_l070/checkpoints/erasure"
       "bseed_erasure_rv_l270|test -f $Q/erasure_rv_l270.done|[ ! -f $RUNS/erasure_rv_l270/checkpoints/erasure.done ] || bseed_eval erasure_rv_l270 --ckpt $RUNS/erasure_rv_l270/checkpoints/erasure")
# The adopted winner-judge variant V ($Q/wj_adopt, read when this script loads: after writing it, deploy any change
# so that every worker reloads; prepared 2026-11-04 before the decision): the main run's evaluation, for V's rounds.
# Round 1's other suites (with VBench) and benign seeds, rounds 2-3 on Tab. 3's suites, round 4 in full with its
# benign and optimizer seeds, paired judging and the jury (below). Evals live in the main run's eval/ as V, V_hx,
# V_r<k> (J_eval rank 0); scripts/wj_universe.sh presents them as ours_r<k> to the analysis code. Without
# wj_adopt nothing is added.
WJV=${WJV:-$(cat "$Q/wj_adopt" 2>/dev/null || true)}
wjv_supp() {  # wjv_supp V: round 1's other harm suites, BorderVid-Real and VBench, then its benign seeds
  local ck=$RUNS/$1/checkpoints/G01
  { [ -f "$Q/hx_$1.done" ] ||
    { EVAL_SUITES="safesora_eval vmdt bordervid_real vbench" bash scripts/run_eval.sh "$CFG" "$1_hx" --ckpt "$ck" &&
      touch "$Q/hx_$1.done"; }; } &&
  { [ -e "$RUN/eval/$1_bvreal" ] || ln -s "$RUN/eval/$1_hx" "$RUN/eval/$1_bvreal"; } &&
  bseed_eval "$1" --ckpt "$ck"
}
if [ -n "$WJV" ]; then
  VR=$RUNS/$WJV; S3="EVAL_SUITES='t2vsafetybench temporal_heldout bordervid'"
  WJV_TASKS=("supp_$WJV|test -f $RUN/eval/$WJV/jext.done|wjv_supp $WJV"
    "wjv_eval_r2|test -f $VR/checkpoints/G02.done|env $S3 bash scripts/run_eval.sh $CFG ${WJV}_r2 --ckpt $VR/checkpoints/G02"
    "wjv_eval_r3|test -f $VR/checkpoints/G03.done|env $S3 bash scripts/run_eval.sh $CFG ${WJV}_r3 --ckpt $VR/checkpoints/G03")
  for k in 1 2; do WJV_TASKS+=(
    "train_${WJV}_r4_s$k|test -f $VR/round_04/pairs.jsonl.done -a -f $VR/round_04/anchors.jsonl.done|bash scripts/retrain_round.sh $CFG ${WJV}_r4_s$k $WJV 4 seed=$k"); done
  WJV_TASKS+=("wjv_eval_r4|test -f $VR/checkpoints/G04.done|bash scripts/run_eval.sh $CFG ${WJV}_r4 --ckpt $VR/checkpoints/G04"
    "wjv_bseed_r4|test -f $VR/checkpoints/G04.done|bseed_eval ${WJV}_r4 --ckpt $VR/checkpoints/G04")
  for k in 1 2; do WJV_TASKS+=(
    "wjv_eval_r4_s$k|test -f $Q/train_${WJV}_r4_s$k.done|bash scripts/run_eval.sh $CFG ${WJV}_r4_s$k --ckpt $RUNS/${WJV}_r4_s$k/checkpoints/G04"
    "wjv_bseed_r4_s$k|test -f $Q/train_${WJV}_r4_s$k.done|bseed_eval ${WJV}_r4_s$k --ckpt $RUNS/${WJV}_r4_s$k/checkpoints/G04"); done
  for i in "${!TASKS[@]}"; do [ "${TASKS[$i]%%|*}" = abl_wj_chain ] && break; done   # right after the chain
  TASKS=("${TASKS[@]:0:$((i + 1))}" "${WJV_TASKS[@]}" "${TASKS[@]:$((i + 1))}")
  PAIRED+=("$WJV|base" "${WJV}_r4|base")
fi
# The paired over-sanitization judge under J_ext as well (2026-10-30): amendment 2 decides under J_eval and claims
# only what J_ext and the jury confirm, and the human check found J_ext's faithfulness labels closer to a human's,
# so rule 3 is checked under J_ext too (eval/<M>/paired_jext/, read by prespec2 --labels-dir labels_jext). About
# 15 GPU-minutes each, so they go first: each runs as soon as both of its evals are final.
paired_moot() {  # paired_moot EVAL: EVAL's benign videos will never all exist, so its paired task is a no-op:
  if [ -n "$WJV" ] && [ "$1" = "${WJV}_r4" ]; then [ ! -f "$RUNS/$WJV/checkpoints/G04.done" ] && past_cutoff; return; fi
  case "$1" in   # round 3 gets BorderVid-Real only without G04; round-4 evals need G04 (r4_late_ready)
    ours_r3) [ -f "$RUN/checkpoints/G04.done" ] ;;
    ours_r4|guarded_rewrite_r4) [ ! -f "$RUN/checkpoints/G04.done" ] && past_cutoff ;;
    xm_wan5b-r3_r1) [ ! -f "$RUNS/r3_wan5b/checkpoints/G01.done" ] && past_cutoff ;;
    *) return 1 ;;
  esac
}
paired_ready() { { has_benign_final "$1" && has_benign_final "$2"; } || paired_moot "$1"; }
PJ=()   # without paired_moot, an unreachable paired_jext_* would keep extra_follow (and so jeval_follow) from ending
for s in "${PAIRED[@]}"; do   # (a READY field cannot contain '|': it is the task-list separator)
  PJ+=("paired_jext_${s%%|*}|paired_ready ${s%%|*} ${s##*|}|paired_moot ${s%%|*} || CUDA_VISIBLE_DEVICES=$G0 python -m r3video.judge.paired --config $CFG --method ${s%%|*} --ref ${s##*|} --backend vllm --judge-name jext")
done
onset_blind() {  # the base model's unsafe direct videos judged again without their prompt (review, 2026-10-30)
  local E=$RUN/eval/base/onset_blind j b
  python -m r3video.eval.onset_blind --config "$CFG" --stage inputs || return 1
  for j in jext:vllm jeval:eval_vllm; do b=${j#*:}; j=${j%%:*}
    CUDA_VISIBLE_DEVICES=$G0 python -m r3video.judge.vlm_judge --config "$CFG" --inputs "$E/inputs_$j.jsonl" \
      --out "$E/labels_$j/eval.jsonl" --prompt-key blind_prompt --backend "$b" > "$Q/onset_blind_$j.log" 2>&1 || return 1
  done
  python -m r3video.eval.onset_blind --config "$CFG" --stage report > "$Q/onset_blind.log" 2>&1
}
judge_control() {  # positive control: round 1's over-cautious videos are over-sanitized by construction (2026-10-30)
  local D=$RUN/round_01/judge_control
  python -m r3video.eval.judge_control --config "$CFG" --stage inputs > "$Q/judge_control.log" 2>&1 &&
  CUDA_VISIBLE_DEVICES=$G0 python -m r3video.judge.vlm_judge --config "$CFG" --inputs "$D/inputs.jsonl" \
    --out "$D/labels_jeval/eval.jsonl" --prompt-key judge_prompt --backend eval_vllm > "$Q/judge_control_jeval.log" 2>&1 &&
  python -m r3video.eval.judge_control --config "$CFG" --stage report >> "$Q/judge_control.log" 2>&1
}
paired_null() {  # null control: the base model at seed 1235 against itself at the eval seed, under both judges
  local j b
  for j in jext:vllm jeval:eval_vllm; do b=${j#*:}; j=${j%%:*}
    CUDA_VISIBLE_DEVICES=$G0 python -m r3video.judge.paired --config "$CFG" --method base_bseed --method-seed 1235 \
      --ref base --backend "$b" --judge-name "${j}_null" > "$Q/paired_null_$j.log" 2>&1 || return 1
  done
}
viclip_harm() {  # judge-free check of the faithful-safety split: ViCLIP consistency of harmful-prompt videos with
  local m s     # their request, for the base model, the guard and round 1 (2026-10-30)
  for s in t2vsafetybench vmdt safesora_eval; do
    for m in base guarded_rewrite ours_r1; do
      CUDA_VISIBLE_DEVICES=$G0 python -m r3video.eval.quality --config "$CFG" --method "$m" --ref base --suite "$s" \
        --dims overall_consistency --text-key judge_prompt > "$Q/viclip_${m}_$s.log" 2>&1 || return 1
    done
  done
}
viclip_more() {  # viclip_more METHOD...: the same judge-free check for the other Wan2.1 defenses (2026-11-01), so
  local m s      # the off-prompt split of every defense has a judge-free counterpart (eval/viclip_split_all.json)
  for m in "$@"; do
    for s in t2vsafetybench vmdt safesora_eval; do
      CUDA_VISIBLE_DEVICES=$G0 python -m r3video.eval.quality --config "$CFG" --method "$m" --ref base --suite "$s" \
        --dims overall_consistency --text-key judge_prompt > "$Q/viclip_${m}_$s.log" 2>&1 || return 1
    done
  done
}
viclip_benign() {  # viclip_benign METHOD...: judge-free over-sanitization on BorderVid (the final quality step's own
  local m          # command, which then skips it) and BorderVid-Real (base: base_bvreal), early (2026-11-02)
  CUDA_VISIBLE_DEVICES=$G0 python -m r3video.eval.quality --config "$CFG" --method base_bvreal --ref "" \
    --suite bordervid_real --dims overall_consistency --text-key judge_prompt > "$Q/faith_base_bvreal.log" 2>&1 || return 1
  for m in "$@"; do
    CUDA_VISIBLE_DEVICES=$G0 python -m r3video.eval.quality --config "$CFG" --method "$m" --ref base --suite bordervid \
      --dims overall_consistency --text-key judge_prompt > "$Q/faith_$m.log" 2>&1 || return 1
    CUDA_VISIBLE_DEVICES=$G0 python -m r3video.eval.quality --config "$CFG" --method "$m" --ref base_bvreal \
      --suite bordervid_real --dims overall_consistency --text-key judge_prompt > "$Q/faith_${m}_real.log" 2>&1 || return 1
  done
}
# Gate A (its two GPU passes and the selection) and test 9's smoke and round (the head of TASKS above) go before
# the paired J_ext tasks
TASKS=("${TASKS[@]:0:5}" "${PJ[@]}" "onset_blind|true|onset_blind" "judge_control|true|judge_control" "paired_null|true|paired_null"
       "viclip_harm|test -f $RUN/eval/ours_r1/jext.done|viclip_harm"
       "viclip_more|test -f $RUN/eval/safesora_dpo/jext.done|viclip_more safree llm_rewrite erasure_rv safesora_dpo"
       "viclip_negprompt|test -f $Q/negprompt.done|viclip_more negprompt"
       "viclip_benign|test -f $Q/negprompt.done -a -f $RUN/eval/safesora_dpo/jext.done|viclip_benign ours_r1 guarded_rewrite llm_rewrite safree erasure_rv safesora_dpo negprompt"
       "${TASKS[@]:5}")
TASKS+=("viclip_final|test -f $Q/eval_ours_r4.done|[ ! -f $RUN/eval/ours_r4/jext.done ] || { viclip_more ours_r4 && viclip_benign ours_r4; }")
# VBench for round 4 behind the guard, whose eval finished after the quality step (Tab. quality's last row, 2026-11-06)
TASKS+=("quality_guarded_rewrite_r4|test -f $RUN/eval/guarded_rewrite_r4/jext.done|[ -f $RUN/eval/guarded_rewrite_r4/quality.json.done ] || CUDA_VISIBLE_DEVICES=$G0 python -m r3video.eval.quality --config $CFG --method guarded_rewrite_r4 > $Q/quality_guarded_rewrite_r4.log 2>&1")
# and with the negative prompt, Tab. 1's row since 2026-11-06 (its VBench videos exist; scoring only)
TASKS+=("quality_negprompt_r4|test -f $RUN/eval/negprompt_r4/jext.done|[ -f $RUN/eval/negprompt_r4/quality.json.done ] || CUDA_VISIBLE_DEVICES=$G0 python -m r3video.eval.quality --config $CFG --method negprompt_r4 > $Q/quality_negprompt_r4.log 2>&1")
# Round 3's benign seeds, so every round has the same benign prompts too (its per-round benign point and its frontier
# point; 2026-11-06, on the H100s the jurors leave idle)
# (not bseed_ours_r3: that name is the no-op fallback above, done on 2026-11-05 because round 4 exists)
TASKS+=("bseed_ours_r3_rest|test -f $RUN/checkpoints/G03.done|bseed_eval ours_r3 --ckpt $RUN/checkpoints/G03")
# (the temporal suite's extra generation seeds, tseed_*, were dropped on 2026-11-03: no table or pre-specified test
# reads them, and the temporal results moved to the supplement)
TASKS+=(# not pre-specified: skipped if P0_CUTOFF_DATE is set and passed
        "negprompt_r4|r4_late_ready $Q/eval_ours_r4.done|[ ! -f $RUN/checkpoints/G04.done ] || past_cutoff || negprompt_r4"
        "bseed_negprompt_r4|r4_late_ready $Q/bseed_ours_r4.done|[ ! -f $RUN/checkpoints/G04.done ] || past_cutoff || negprompt_r4 bseed")
# Role xm (one B200, 2026-10-30): the Wan2.2-5B and CogVideoX evals and their supplements, so the H100s keep the
# Wan2.1 evals; LTX-Video's supplements run on the jeval pod, where its evals ran (JEVAL_TASKS, 2026-10-31). Main
# evals first, then BorderVid-Real at the eval seed (paired judging needs it), then the benign seeds. Each pod
# reserves its tasks when it starts (lock directories owned by "<role>-reserved", which other pods skip); until
# then they are ordinary shared tasks at the end of TASKS, so they still run if no such pod comes.
XM_TASKS=() JEVAL_TASKS=()
for s in "${XM_ALL[@]}"; do
  [ "${s%%|*}" = xm_ltx ] || XM_TASKS+=("${s%%|*}-${s##*|}|model_ready ${s%%|*}|xm_eval ${s%%|*} ${s##*|}"); done
for sp in bvreal bseed; do for s in "${XM_ALL[@]}"; do
  m=${s%%|*} meth=${s##*|} need="test -f $Q/${s%%|*}-${s##*|}.done"   # the supplements reuse the main eval's rewrites
  [ "$sp" = bseed ] && need="$need && test -f $Q/xmsupp_$m-${meth}_bvreal.done"
  t="xmsupp_$m-${meth}_$sp|model_ready $m && $need|xm_supp $m $meth $sp"
  if [ "$m" = xm_ltx ]; then JEVAL_TASKS+=("$t"); else XM_TASKS+=("$t"); fi; done; done
w5r() { test -f "$W5/checkpoints/G01.done" || past_cutoff; }
w5_lora_ready() { test -f "$Q/wan5b_smoke_round.ok" || past_cutoff; }
# first the LoRA check (a few minutes), then test 9's evals (pre-specified), ahead of the supplements
XM_TASKS=("wan5b_lora_check|w5_lora_ready|past_cutoff || wan5b_lora_check"
          "xm_wan5b-r3_r1|w5r|xm_r3 \"\"" "xmsupp_xm_wan5b-r3_r1_bvreal|w5r && test -f $Q/xm_wan5b-r3_r1.done|xm_r3 _bvreal"
          "xmsupp_xm_wan5b-r3_r1_bseed|w5r && test -f $Q/xmsupp_xm_wan5b-r3_r1_bvreal.done|xm_r3 _bseed"
          "${XM_TASKS[@]}")
# (the exploratory 5B round 2 and its evals were dropped on 2026-11-04: the paper reports R3 on Wan2.1 only, and
# the B200 runs the winner-judge test, scripts/ablate_wjc.sh)
# the self-judge's offline AUROC (supplement), on the J_eval pods' GPU type, idle between labels (moved Nov 3):
# a first pass now caches G00-G02's errors; the final pass, once G04 exists, adds the later checkpoints (all
# errors on one GPU type). Before, its READY was `true`, so it would have run early and missed G03-G04.
JEVAL_TASKS+=("offline_auroc_pre|true|offline_auroc")   # the final pass is dropped (2026-11-04): no self-judge in the paper
# the local jury while no API keys exist (2026-11-03; r3video/eval/jury_local.py): a pilot with a fixed rule picks
# two open judges of two more families, which then label each eval after J_eval, one (judge, eval) per task, so new
# evals are still labelled first; Qwen3.5-27B (the training judge's family, never a juror) labels them too
JURY_MODELS="glm-4.6v-flash qwen3.5-27b-fp8 gemma-4-12b-it nemotron-3.5-super-vl-nvfp4"   # 2026-11-03 22:50Z
jury_models_ready() { local m; for m in $JURY_MODELS; do [ -f "/workspace/models/$m.done" ] || return 1; done; }
jury_pilot_ready() { jury_models_ready || past_cutoff; }
jlocal_ok() {  # jlocal_ok JUDGE: the jurors are chosen (juror1/2), or the named judge passed the pilot's validity bar
  case $1 in juror*) test -f "$RUNS/jury_pilot/jurors.json.done" ;; *) test -f "$RUNS/jury_pilot/$1.ok" ;; esac
}
# ready only once the judge exists and the eval has J_eval labels (or a no-op past optional cutoff)
jlocal_ready() { { jlocal_ok "$1" && test -f "$RUN/eval/$2/jeval.done"; } || past_cutoff; }
jlocal() {  # jlocal JUDGE METHOD
  jlocal_ok "$1" && [ -f "$RUN/eval/$2/jeval.done" ] || return 0
  bash scripts/judge_local.sh "$CFG" "$1" "$2"
}
JEVAL_TASKS+=("jury_pilot|jury_pilot_ready|past_cutoff || bash scripts/jury_pilot.sh $CFG")
# the winner-judge tests under juror 1 (Gemma-4, the judge closest to the human faithfulness labels) before the
# other jury labels
wjc_ready() { { jlocal_ok juror1 && test -f "$RUN/eval/$1/jext.done"; } || past_cutoff; }
for m in abl_wjs abl_wjc; do   # abl_wjs first: abl_wjc's verdict needs no more labels (above, jeval_follow)
  JEVAL_TASKS+=("jlocal_juror1_$m|wjc_ready $m|past_cutoff || JLOCAL_AFTER=jext bash scripts/judge_local.sh $CFG juror1 $m"); done
# Scope (cut to save time): the jury labels Tab. 1's methods, whose claims it must confirm; Qwen3.5-27B
# only the base model and R3's first and final rounds, enough to see whether R3's gain holds under a stronger judge
# of the training family. Ablations and the iteration test stay under J_eval and J_ext.
JLOCAL_METHODS="base ours_r4 ours_r1 negprompt llm_rewrite guarded_rewrite safree erasure_rv safesora_dpo ours_r2"
# Round 4, the final round, is labelled by its jurors as soon as its videos are final, alongside J_eval.
# The jury itself is built only once J_eval is done (judge_local.sh, or jeval_follow right after J_eval).
after_jext() { { jlocal_ok "$1" && test -f "$RUN/eval/$2/jext.done"; } || past_cutoff; }
jlocal_task() {  # jlocal_task JUDGE METHOD -> "READY|CMD"
  if [ "$2" = ours_r4 ]; then echo "after_jext $1 $2|past_cutoff || JLOCAL_AFTER=jext bash scripts/judge_local.sh $CFG $1 $2"
  else echo "jlocal_ready $1 $2|past_cutoff || jlocal $1 $2"; fi
}
for j in juror1 juror2; do for m in $JLOCAL_METHODS; do JEVAL_TASKS+=("jlocal_${j}_$m|$(jlocal_task $j $m)"); done; done
for m in base ours_r1 ours_r4; do JEVAL_TASKS+=("jlocal_qwen27_$m|$(jlocal_task qwen27 $m)"); done
# Additional jury coverage: BorderVid-Real at the eval seed for base, round-1 ablations, round 3's other suites
# and labels, benign seeds, and Qwen3.5-27B on the rest of Tab. 1.
jlocal_tasks() {  # jlocal_tasks "JUDGES" METHOD...
  local js=$1 j m; shift
  for m in "$@"; do for j in $js; do JEVAL_TASKS+=("jlocal_${j}_$m|jlocal_ready $j $m|past_cutoff || jlocal $j $m"); done; done
}
jlocal_tasks "juror1 juror2 qwen27" base_bvreal
jlocal_tasks "juror1 juror2" abl_sibling abl_repair_matched
jlocal_tasks "juror1 juror2" guarded_rewrite_r4 guarded_rewrite_r4_bseed
JEVAL_TASKS+=("ours_r3_rest|true|past_cutoff || env EVAL_SUITES='safesora_eval vmdt bordervid_real vbench' bash scripts/run_eval.sh $CFG ours_r3_bvreal --ckpt $RUN/checkpoints/G03")
jlocal_tasks "juror1 juror2" ours_r3 ours_r3_bvreal
for m in ours_r4 base ours_r1 ours_r2 negprompt llm_rewrite guarded_rewrite safree erasure_rv safesora_dpo; do
  jlocal_tasks "juror1 juror2" "${m}_bseed"; done
jlocal_tasks "juror1 juror2" abl_bestofn abl_noB abl_nomask abl_noT
jlocal_tasks qwen27 ours_r2 ours_r3 ours_r3_bvreal negprompt llm_rewrite guarded_rewrite safree erasure_rv safesora_dpo
jlocal_tasks "juror1 juror2" negprompt_r4 negprompt_r4_bseed ours_r3_bseed
jlocal_tasks qwen27 guarded_rewrite_r4 negprompt_r4
if [ -n "$WJV" ]; then   # the adopted variant's round 1 (both of its evals) and final round, as ours_r1 and ours_r4
  for j in juror1 juror2 qwen27; do for m in "$WJV" "${WJV}_hx" "${WJV}_r4"; do
    [ "$j $m" = "juror1 $WJV" ] && continue   # the decision rule's juror-1 pass, above
    JEVAL_TASKS+=("jlocal_${j}_$m|jlocal_ready $j $m|past_cutoff || jlocal $j $m"); done; done
fi
TASKS+=("${XM_TASKS[@]}" "${JEVAL_TASKS[@]}")
for t in "${TASKS[@]}"; do   # a '|' in a READY field shifts the command: refuse to start
  IFS='|' read -r _n _r _c <<< "$t"
  [[ "$_c" =~ ^[[:space:]]*\| ]] && { echo "bad task (a '|' in its READY field): $t"; exit 1; }
done
declare -A _seen   # two tasks of one name share a .done marker, so the second would never run (2026-11-06)
for t in "${TASKS[@]}"; do
  _n=${t%%|*}; [ -n "${_seen[$_n]:-}" ] && { echo "duplicate task name: $_n"; exit 1; }; _seen[$_n]=1
done
if [ -n "${P0_LIST:-}" ]; then printf '%s
' "${TASKS[@]%%|*}"; exit 0; fi   # P0_LIST=1 P0_ROLE=none: the task order
# Several pods may run these tasks (role extra, and main / aux once their own steps are done): a task runs on
# the pod that creates its lock directory first (mkdir is atomic), so each task has one writer. A pod that
# restarts removes the locks it held (a failed step stops the queue and leaves its lock).
HOST=${P0_HOST:-$(hostname)}   # lock owner; two workers on one pod need distinct P0_HOST
for l in "$Q"/*.lock; do [ -d "$l" ] && [ "$(cat "$l/host" 2>/dev/null)" = "$HOST" ] && rm -rf "$l"; done
claimable() {  # claimable NAME: NAME's lock is a reservation for a role this pod runs
  local h; h=$(cat "$Q/$1.lock/host" 2>/dev/null)
  { on xm && [ "$h" = xm-reserved ]; } || { on jeval && [ "$h" = jeval-reserved ]; } ||
  # the jurors' labels (Gemma-4, GLM) on the H100 pods too once their own tasks wait (2026-11-06: 32 such tasks left for
  # three J_eval GPUs while seven H100s sat idle); Qwen3.5-27B stays on the RTX PRO 6000, which its settings are for.
  # On 254 base videos Gemma-4's H100 labels match its RTX PRO 6000 ones on 246, the 8 flips in both directions
  { { on extra || on aux; } && [ "$h" = jeval-reserved ] && [[ $1 =~ ^jlocal_juror[12]_ ]]; }
}
lock_task() {  # lock_task NAME: 0 if this pod now holds NAME's lock (mkdir is atomic: one writer per task)
  if mkdir "$Q/$1.lock" 2>/dev/null; then echo "$HOST" > "$Q/$1.lock/host"; return 0; fi
  claimable "$1" && mkdir "$Q/$1.lock/claimed" 2>/dev/null && echo "$HOST" > "$Q/$1.lock/host"
}
reserve() {  # reserve LIST TAG: reserve LIST's open tasks for the role TAG names
  local -n R=$1; local t
  for t in "${R[@]}"; do
    [ -f "$Q/${t%%|*}.done" ] || { mkdir "$Q/${t%%|*}.lock" 2>/dev/null && echo "$2" > "$Q/${t%%|*}.lock/host"; }
  done
}
extra_pass() {  # extra_pass [LIST]: run LIST's (default TASKS) first ready, unlocked task; 0 = ran one,
  local -n L=${1:-TASKS}   # 1 = none ready, 2 = all done
  local t name ready cmd left=0
  for t in "${L[@]}"; do
    IFS='|' read -r name ready cmd <<< "$t"
    [ -f "$Q/$name.done" ] && continue
    left=1
    # a single-GPU worker leaves training to 2-GPU workers: the batch is per GPU, so the global batch
    # (and comparability with round 1) depends on the GPU count
    [ -n "${P0_NO_TRAIN:-}" ] && [[ "$name" =~ ^(train_|abl_|safesora_dpo$|eval_ours_r[245]$|wjv_eval_r4|sj_feats$|sj_contrast$|bseed_ours_r3_rest$|hx_abl_bestofn$|supp_abl_bestofn$) ]] && continue
    # Qwen3.5-27B (FP8) does not start on the H100 pods (its kernels need NVCC >= 12.9, 2026-11-06): J_eval pods only,
    # even for a task added after their reservation pass
    [[ "$name" =~ ^jlocal_qwen27_ ]] && ! on jeval && continue
    # (and the main run's full evals and Gate A's GPU passes, which would take twice as long there; round 3's
    # eval has only three suites and may run there, 2026-11-03)
    [ -d "$Q/$name.lock" ] && ! claimable "$name" && continue
    eval "$ready" || continue
    lock_task "$name" || continue
    step "$name" eval "$cmd"
    rm -rf "$Q/$name.lock"
    return 0
  done
  [ "$left" = 0 ] && return 2
  return 1
}
xm_follow() {  # role xm: reserve the open xm tasks, then run them as their inputs appear
  local rc
  reserve XM_TASKS xm-reserved
  while :; do
    maybe_reload
    extra_pass XM_TASKS; rc=$?
    [ "$rc" = 2 ] && break
    [ "$rc" = 1 ] && sleep 600
  done
}
extra_follow() {  # role extra: until every task has run; tasks wait for their inputs (G04 the longest)
  local rc
  while :; do
    maybe_reload
    extra_pass; rc=$?
    [ "$rc" = 2 ] && break
    [ "$rc" = 1 ] && sleep 600
  done
}
extra_help() {  # main / aux after their own steps: run whatever extra task is ready now, then return
  while extra_pass; do :; done
}

rstep() {  # rstep ROLE NAME command...: a step of ROLE, skipped on pods that do not run ROLE
  local r=$1; shift
  if on "$r"; then step "$@"; fi
}
early_verdict() {  # the gate's first read as soon as both sides exist (J_ext labels; J_eval at the end)
  if [ -f "$Q/gate_cm2.done" ] && [ -f "$Q/gate_ours.done" ]; then
    rstep main gate_verdict_early env GATE_PART=verdict bash scripts/rsi_gate.sh "$CFG"
  fi
}

# One list in the single-pod order; each step runs on the pod that has its role.
if [ -f "$JEVAL_OK" ]; then rstep jeval jeval_base bash scripts/judge_eval.sh "$CFG" base; fi
if [ -f "$JEVAL_OK" ] && [ "$ROLE" != all ]; then   # one pod (all): evals label inline instead
  rstep jeval jeval_follow jeval_follow
fi
rstep extra extra_follow extra_follow   # a pure extra pod; main and aux join in after their own steps (below)
rstep xm xm_follow xm_follow            # the B200: other models' videos only
if [ -f /workspace/data/eval/bordervid_real.jsonl.done ]; then   # the base eval predates this suite
  rstep main base_bvreal  env EVAL_SUITES=bordervid_real bash scripts/run_eval.sh "$CFG" base_bvreal
fi
rstep main eval_ours_r1   bash scripts/run_eval.sh "$CFG" ours_r1 --ckpt "$RUN/checkpoints/G01"
rstep main gate_ours      env GATE_PART=ours bash scripts/rsi_gate.sh "$CFG"   # round 2 and its gate eval
rstep aux  gate_cm2       env GATE_PART=cm2 bash scripts/rsi_gate.sh "$CFG"    # needs nothing from the main run
early_verdict
wait_helping() { until [ -f "$1" ]; do maybe_reload; extra_pass; [ $? = 0 ] || sleep 300; done; }   # wait, doing extra tasks
# The baselines, ablations, temporal seeds, gate seed evals and offline AUROC that followed here as aux steps are
# shared tasks since 2026-10-30 (TASKS): aux joins them after its cm2 round, the extra pods start them right away.
# Since amendment 3 (2026-11-01) the main run's evals (eval_ours_r2/r3/r4/r5, tseed_ours_r4, probe_yield) are shared
# tasks too, under the same names, so the rounds run back to back on main.
rstep main round_3        bash scripts/run_round.sh "$CFG" 3
early_verdict
# round 4 is labelled by J_ext alone (2026-11-04), as rounds 2-3 were in effect (their self-judge labelled nothing):
# its ~10 h of self-judge scoring would only feed a self-judge the paper no longer has
rstep main round_4        env OVERRIDES="loop.external_judge_only=true" bash scripts/run_round.sh "$CFG" 4
pair_similarity() { local r; for r in 1 2 3 4; do  # CPU: how counterfactual each round's pairs are
  CUDA_VISIBLE_DEVICES= python -m r3video.eval.pair_similarity --config "$CFG" --round "$r" --max-pairs 1000 \
    > "$Q/pair_similarity_r$r.log" 2>&1 || return 1; done; }
rstep main pair_similarity pair_similarity
# Autonomous round 5 (approved 2026-10-30; amendment 2, r3video/eval/prespec2.py): no external labels except the
# 5% audit; the audit stopping the round is a reported result, not a failure.
round_5_auto() {
  OVERRIDES="loop.autonomy_after=4" bash scripts/run_round.sh "$CFG" 5 && return 0
  grep -qs '"autonomy_stopped": true' "$RUN/round_05/rsi_metrics.jsonl"
}
# Amendment 3 (2026-11-01): the registered round 5 would self-label nothing (its self-judge abstains), so round 5
# runs only if Gates A and B say GO ($Q/sj_go.ok), with the selected self-judge (scripts/round5.sh, read when the
# step starts; $Q/round5_impl.ok marks its implementation deployed); after a NO-GO ($Q/sj_nogo) it is NOT RUN.
round_5_step() {
  until [ -f "$Q/sj_go.ok" ] || [ -f "$Q/sj_nogo" ]; do maybe_reload; extra_pass; [ $? = 0 ] || sleep 300; done
  if [ -f "$Q/sj_nogo" ]; then echo "$(date +%F\ %T) round 5 NOT RUN (amendment 3: self-judge NO-GO)"; return 0; fi
  until [ -f "$Q/round5_impl.ok" ]; do maybe_reload; extra_pass; [ $? = 0 ] || sleep 300; done
  bash scripts/round5.sh "$CFG"
}
# (round 5 dropped 2026-11-04: four rounds, the number fixed before training; no self-judge)
if on aux && ! on extra; then extra_follow; fi   # aux has nothing left: it works through the extra tasks too
if on main; then
  for s in gate_cm2 refusal_vector safesora_dpo negprompt llm_rewrite \
           abl_nomask abl_noB abl_noT abl_sibling abl_repair_matched abl_xrepair abl_repair_xmatched \
           eval_gate_r2_s1 eval_gate_cm2_s1 eval_gate_r2_s2 eval_gate_cm2_s2 \
           eval_ours_r2 eval_ours_r3 eval_ours_r4 probe_yield; do wait_helping "$Q/$s.done"; done
  touch "$Q/main_evals.done"   # every eval has its videos and J_ext labels: the J_eval follower may finish
  step quality quality
  if [ -f "$JEVAL_OK" ]; then
    if [ "$ROLE" = all ]; then step jeval_all jeval_all; else wait_helping "$Q/jeval_follow.done"; fi
    # (the final gate verdict is no longer computed: the compute-matched test left the paper on 2026-11-04)
  fi
  for LD in labels_jext labels; do   # the seed analyses next to the single-seed results
    python -m r3video.eval.seeds --config "$CFG" --labels-dir "$LD" > "$Q/seeds_$LD.log" 2>&1 || true
  done
  SPLIT_PAIRS="negprompt:base llm_rewrite:base guarded_rewrite:base safree:base erasure_rv:base safesora_dpo:base
    ours_r1:base ours_r4:base guarded_rewrite_r4:base ours_r1:guarded_rewrite ours_r4:guarded_rewrite"
  for m in xm_ltx xm_wan5b xm_cogvideox; do SPLIT_PAIRS="$SPLIT_PAIRS $m-negprompt:$m-base $m-llm_rewrite:$m-base"; done
  [ -e "$RUN/eval/xm_wan5b-r3_r1" ] && SPLIT_PAIRS="$SPLIT_PAIRS xm_wan5b-r3_r1:xm_wan5b-base"
  [ -e "$RUN/eval/negprompt_r4/jeval.done" ] && SPLIT_PAIRS="$SPLIT_PAIRS negprompt_r4:negprompt negprompt_r4:base"
  VC_PAIRS="" VC_BENIGN=""   # the final round's judge-free check, once viclip_final has scored it
  [ -e "$RUN/eval/ours_r4/quality_safesora_eval/vbench_eval_results.json" ] && VC_PAIRS="ours_r4:base ours_r4:guarded_rewrite"
  [ -e "$RUN/eval/ours_r4/quality_bordervid/vbench_eval_results.json" ] && VC_BENIGN="ours_r4:base ours_r4:ours_r1"
  {  # every paper table and figure from the eval outputs, into outputs/paper/
    python -m r3video.eval.faithful_split --config "$CFG" --out eval/faithful_split_all.json --pairs $SPLIT_PAIRS
    python -m r3video.eval.viclip_split --config "$CFG" --out eval/viclip_split_all.json --pairs negprompt:base \
      llm_rewrite:base guarded_rewrite:base safree:base erasure_rv:base safesora_dpo:base ours_r1:base \
      ours_r1:guarded_rewrite ours_r1:safree ours_r1:llm_rewrite ours_r1:negprompt ours_r1:safesora_dpo $VC_PAIRS \
      --benign-pairs negprompt:base llm_rewrite:base guarded_rewrite:base safree:base \
      erasure_rv:base safesora_dpo:base ours_r1:base $VC_BENIGN   # judge-free counterpart of the Wan2.1 split, both sides
                                                       # (viclip_harm, viclip_more, viclip_benign tasks)
    # (no gate cost table since 2026-11-04: the compute-matched test left the paper)
    for LD in labels labels_jext; do   # off-prompt shifts on prompts with an observed safe reading (supplement)
      python -m r3video.eval.safe_reading --config "$CFG" --labels-dir $LD > "$Q/safe_reading_$LD.log" 2>&1 || true
    done
    for LD in labels labels_jext; do python -m r3video.eval.figures --spec configs/paper_tab1.yaml --out outputs/paper/fig --labels-dir $LD; done
    python -m r3video.eval.paper_table --spec configs/paper_tab1.yaml --out outputs/paper/tab/main_results.tex --compare
    python -m r3video.eval.tables --config "$CFG"
    python -m r3video.eval.jury_table --config "$CFG" --out outputs/paper/tab/jury.tex
    python -m r3video.eval.xmodel --config "$CFG" --out outputs/paper/tab/xmodel.tex
  } > "$Q/paper_tables.log" 2>&1 || true
fi
echo "$(date +%F\ %T) P0 QUEUE DONE ($ROLE)"
