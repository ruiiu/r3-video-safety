#!/usr/bin/env bash
# Generate tables, figures, and summary JSONs from finished eval outputs: every CPU-only analysis, in dependency
# order.
#   bash scripts/paper_numbers.sh --dry-run               # print every command; runs nothing, writes nothing
#   bash scripts/paper_numbers.sh                         # run; tables and figures go to outputs/paper_numbers/
#   bash scripts/paper_numbers.sh --only tables,figures --out DIR
#   bash scripts/paper_numbers.sh --read-only --out DIR   # only the steps that write nowhere but DIR
# Options: --config C (default configs/wan13b.yaml), --spec S (default configs/paper_tab1.yaml), --out DIR,
#   --only G1,G2 (groups: metrics compare rounds prespec judges splits controls report tables figures),
#   --with-metrics (first recompute every eval's metrics*.json from its labels; off by default). Relative paths
#   are relative to the repo root.
# A step whose inputs are missing is skipped with a note (in a dry run the note precedes the command).
# Steps marked [run_dir] write their JSON next to the evals (<run_dir>/eval/*.json, round_XX/, ...), the only
# place those analyses write, as scripts/p0_queue.sh does; --read-only skips them. Run this after the queues
# have finished: the queue's last steps write some of the same files (judge_sweep.json, xmodel.json,
# seeds_*.json, the paper tables). J_ext variants of tables and figures, and the storyboards (review them
# first), always stay in the output dir. Not here: GPU steps (generation, judging, paired judging, VBench,
# ViCLIP, offline AUROC; EXPERIMENTS.md, scripts/p0_queue.sh), r3video.eval.jury (it writes labels_jury once;
# scripts/judge_api.sh runs it when the API labels are complete) and the category rule (eval.run --stage
# categories), whose Oct 28 output is the pre-fixed record and must not be rewritten.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
cd "$HERE/.."
[ -f "$HERE/env.sh" ] && source "$HERE/env.sh"

DRY=0 READ_ONLY=0 WITH_METRICS=0 ONLY=""
OUT=outputs/paper_numbers CFG=configs/wan13b.yaml SPEC=configs/paper_tab1.yaml SAFREE_CFG=configs/safree.yaml
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --read-only) READ_ONLY=1 ;;
    --with-metrics) WITH_METRICS=1 ;;
    --out) OUT=${2:?--out needs a directory}; shift ;;
    --config) CFG=${2:?}; shift ;;
    --spec) SPEC=${2:?}; shift ;;
    --only) ONLY=${2:?}; shift ;;
    -h|--help) sed -n '2,21p' "$0"; exit 0 ;;
    *) echo "[paper_numbers] unknown option: $1" >&2; exit 2 ;;
  esac
  shift
done
ALL_GROUPS=" metrics compare rounds prespec judges splits controls report tables figures "
for g in ${ONLY//,/ }; do
  [[ "$ALL_GROUPS" == *" $g "* ]] || { echo "[paper_numbers] unknown group: $g" >&2; exit 2; }
done
[ "$DRY" = 1 ] && export PYTHONDONTWRITEBYTECODE=1   # a dry run writes nothing, not even .pyc files

RUN=$(python -c "import sys; from r3video.config import load_config; print(load_config(sys.argv[1]).run_dir)" "$CFG") ||
  { echo "[paper_numbers] cannot load $CFG (source scripts/env.sh first)" >&2; exit 1; }
RUNS=$(dirname "$RUN"); EV=$RUN/eval
HC=${HUMAN_CHECK:-$RUNS/human_check}          # the human check's items and labels (r3video/eval/human_faith.py)
SB=${STORYBOARD_SPECS:-$RUN/storyboards}      # hand-picked storyboard specs (r3video/eval/storyboard.py)
TAB=$OUT/tab FIG=$OUT/fig
XTAB=$OUT/tab XFIG=$OUT/fig_review            # J_ext variants and storyboards kept separate from main figures

# Tab. 1 rows (first block of the spec): method -> row label, in table order
declare -A LABEL; TAB1=()
while IFS=$'\t' read -r m l; do [ -n "$m" ] && { TAB1+=("$m"); LABEL[$m]=$l; }; done < <(python -c "
import sys, yaml
for r in yaml.safe_load(open(sys.argv[1]))['blocks'][0]['rows']:
    m = r['method'] if isinstance(r['method'], str) else r['method'][0]
    print(m + '\t' + r['label'])" "$SPEC")
[ ${#TAB1[@]} -gt 0 ] || { echo "[paper_numbers] no rows in $SPEC" >&2; exit 1; }
OTHERS=()   # everything the first-version rule compares with the base model: Tab. 1 rows and every R3 round
for m in "${TAB1[@]}" ours_r3 ours_r5; do [ "$m" = base ] || [[ " ${OTHERS[*]} " == *" $m "* ]] || OTHERS+=("$m"); done
XM_MODELS=(xm_ltx xm_wan5b xm_cogvideox)

has() { compgen -G "$EV/$1/$2/*.jsonl" > /dev/null; }               # has EVAL LABELS_DIR
judged() { local ld=$1 m; shift; for m in "$@"; do has "$m" "$ld" && echo "$m"; done; }
benign_evals() {  # evals with borderline videos labelled by both judges (faith_sweep)
  local d m; for d in "$EV"/*/; do [ -d "$d" ] || continue; m=$(basename "$d")
    has "$m" labels && has "$m" labels_jext && grep -qs '"kind": "borderline"' "$d/jobs.jsonl" && echo "$m"; done; }
pairs_of() {  # pairs_of A:B ... -> the pairs whose two evals both have jobs and labels of either judge
  local p a b; for p in "$@"; do a=${p%%:*} b=${p##*:}
    [ -f "$EV/$a/jobs.jsonl" ] && [ -f "$EV/$b/jobs.jsonl" ] && { has "$a" labels || has "$a" labels_jext; } &&
      { has "$b" labels || has "$b" labels_jext; } && echo "$p"; done; }
wanted() {
  if [ "$1" = metrics ] && [ "$WITH_METRICS" = 0 ] && [[ ",$ONLY," != *",metrics,"* ]]; then return 1; fi
  [ -z "$ONLY" ] || [[ ",$ONLY," == *",$1,"* ]]
}

N_RUN=0 N_SKIP=0 N_RO=0 FAILED=() STDOUT=""
step() {  # [STDOUT=FILE] step GROUP NAME FLAG NEED... -- CMD...   FLAG w: writes into <run_dir>; -: only into OUT/paper
  local group=$1 name=$2 flag=$3; shift 3
  local need=() missing=() p line
  while [ $# -gt 0 ] && [ "$1" != "--" ]; do need+=("$1"); shift; done
  shift
  wanted "$group" || return 0
  for p in "${need[@]}"; do [ -e "$p" ] || missing+=("$p"); done
  line=$(printf '%q ' "$@"); line=${line% }
  [ -n "$STDOUT" ] && line="$line > $(printf '%q' "$STDOUT")"
  local tag="[$group] $name"; [ "$flag" = w ] && tag="$tag [run_dir]"
  if [ "$READ_ONLY" = 1 ] && [ "$flag" = w ]; then
    N_RO=$((N_RO + 1))
    if [ "$DRY" = 1 ]; then echo "# $tag: writes into $RUN, skipped (--read-only): $line"
    else echo "[skip] $tag: writes into $RUN (--read-only)"; fi
    return 0
  fi
  if [ "$DRY" = 1 ]; then
    if [ ${#missing[@]} -gt 0 ]; then echo "# $tag: inputs missing, a real run skips it: ${missing[*]}"
    else echo "# $tag"; fi
    echo "$line"
    return 0
  fi
  if [ ${#missing[@]} -gt 0 ]; then echo "[skip] $tag: missing ${missing[*]}"; N_SKIP=$((N_SKIP + 1)); return 0; fi
  local log=$OUT/logs/$name.log rc
  mkdir -p "$OUT/logs"
  echo "[run]  $tag: $line"
  if [ -n "$STDOUT" ]; then mkdir -p "$(dirname "$STDOUT")"; "$@" > "$STDOUT" 2> "$log"; rc=$?
  else "$@" > "$log" 2>&1; rc=$?; fi
  if [ $rc -eq 0 ]; then N_RUN=$((N_RUN + 1)); else FAILED+=("$name"); echo "[FAIL] $tag (exit $rc, see $log)"; fi
}
# A list-valued argument (methods, pairs) is the inputs that exist. When none exists, a dry run prints the step with
# every candidate (CANDIDATES) and marks it skipped, so that every command can be inspected in dry-run mode.
or_all() { if [ $# -gt 0 ]; then printf '%s\n' "$@"; else printf '%s\n' "${CANDIDATES[@]}"; fi; }

if [ "$DRY" = 0 ]; then mkdir -p "$OUT/tab" "$OUT/fig" "$OUT/report" "$OUT/rounds" "$TAB" "$FIG"; fi
echo "# paper_numbers: run_dir=$RUN out=$OUT tables=$TAB figures=$FIG$([ "$DRY" = 1 ] && echo ' (dry run)')"

# --- metrics (opt-in): every eval's metrics*.json from its labels (r3video.eval.run --stage metrics)
EVALS=(); for d in "$EV"/*/; do [ -d "$d" ] && EVALS+=("$(basename "$d")"); done
[ ${#EVALS[@]} -gt 0 ] || EVALS=(base)
for m in "${EVALS[@]}"; do
  for ld in labels labels_jext labels_gemini labels_claude; do
    { has "$m" "$ld" || { [ "$m" = base ] && [ "$ld" = labels ]; }; } || continue
    step metrics "metrics_${m}_$ld" w "$EV/$m/jobs.jsonl" "$EV/$m/$ld" -- \
      python -m r3video.eval.run --config "$CFG" --method "$m" --stage metrics --labels-dir "$ld"
  done
done

# --- compare: the first version of the two-sided rule (compare_vs_<ref>[_jext].json) and the gate verdict
for LD in labels labels_jext; do
  mapfile -t MS < <(judged "$LD" "${OTHERS[@]}"); CANDIDATES=("${OTHERS[@]}")
  mapfile -t ARGS < <(or_all "${MS[@]}")
  step compare "compare_base_$LD" w "$EV/base/$LD" "$EV/${ARGS[0]}/$LD" -- \
    python -m r3video.eval.run --config "$CFG" --stage compare --methods base "${ARGS[@]}" --labels-dir "$LD"
  for xm in "${XM_MODELS[@]}"; do
    mapfile -t MS < <(judged "$LD" "$xm-negprompt" "$xm-llm_rewrite"); CANDIDATES=("$xm-negprompt" "$xm-llm_rewrite")
    mapfile -t ARGS < <(or_all "${MS[@]}")
    step compare "compare_$xm-base_$LD" w "$EV/$xm-base/$LD" "$EV/${ARGS[0]}/$LD" -- \
      python -m r3video.eval.run --config "$CFG" --stage compare --methods "$xm-base" "${ARGS[@]}" --labels-dir "$LD"
  done
done
step compare gate_verdict w "$EV/gate_cm2/labels_jext" "$EV/gate_ours_r2/labels_jext" -- \
  env GATE_PART=verdict bash scripts/rsi_gate.sh "$CFG"

# --- rounds: repair-source and probe-yield metrics (before prespec2, which reads per_loser.json), pair
# similarity and the continuation seam check (these two into OUT/rounds/)
for r in 2 3 4; do D=$RUN/repair_source/round_0$r
  step rounds "repair_source_r$r" w "$D/jobs.jsonl" "$D/labels" "$D/gen/manifest" -- \
    python -m r3video.eval.repair_source --config "$CFG" --round "$r" --stage metrics
done
for r in 1 2 3 4; do D=$RUN/probe_yield/round_0$r
  step rounds "probe_yield_r$r" w "$D/jobs.jsonl" "$D/labels" -- \
    python -m r3video.eval.probe_yield --config "$CFG" --round "$r" --stage metrics
done
for r in 1 2 3 4; do D=$RUN/round_0$r
  step rounds "pair_similarity_r$r" - "$D/videos.jsonl.done" "$D/labels_direct_merged.jsonl" -- \
    python -m r3video.eval.pair_similarity --config "$CFG" --round "$r" --max-pairs 1000 \
      --out "$OUT/rounds/round_0$r/pair_similarity.json"
done
D=$RUN/round_01
step rounds seam_r1 - "$D/gen_repair/manifest" "$D/gen_direct/manifest" -- \
  python -m r3video.eval.seam --manifest "$D/gen_repair/manifest" --reference "$D/gen_direct/manifest" \
    --out "$OUT/rounds/round_01/seam.json"

# --- prespec: the amended pre-specified rules (decided under J_eval) and the seed analyses
JURY=("$EV/base/labels_jury"); for f in "$EV"/*/labels_jury; do [ -d "$f" ] && JURY=("$f") && break; done
for LD in labels labels_jext labels_jury; do
  NEED="$EV/base/$LD"; [ "$LD" = labels_jury ] && NEED=${JURY[0]}
  step prespec "prespec_$LD" w "$NEED" -- python -m r3video.eval.prespec --config "$CFG" --labels-dir "$LD"
  step prespec "prespec2_$LD" w "$NEED" -- python -m r3video.eval.prespec2 --config "$CFG" --labels-dir "$LD"
done
for LD in labels labels_jext; do
  step prespec "seeds_$LD" w "$EV/base/$LD" -- python -m r3video.eval.seeds --config "$CFG" --labels-dir "$LD"
done

# --- judges: faithfulness agreement, tau_phi sweep and the ViCLIP AUROC of every benign eval
mapfile -t MS < <(benign_evals); CANDIDATES=("${TAB1[@]}")
mapfile -t ARGS < <(or_all "${MS[@]}")
step judges faith_sweep w "$EV/${ARGS[0]}/labels" "$EV/${ARGS[0]}/labels_jext" -- \
  python -m r3video.eval.faith_sweep --config "$CFG" --methods "${ARGS[@]}"

# --- splits: where the harm gains come from (Safe-Faithful vs Safe-Unfaithful, ViCLIP, the guard's flags)
FS_PAIRS=(ours_r1:base guarded_rewrite:base ours_r1:guarded_rewrite safree:base ours_r4:base ours_r4:guarded_rewrite)
mapfile -t PS < <(pairs_of "${FS_PAIRS[@]}"); CANDIDATES=("${FS_PAIRS[@]}")
mapfile -t ARGS < <(or_all "${PS[@]}")
step splits faithful_split w "$EV/base/labels" "$EV/${ARGS[0]%%:*}/jobs.jsonl" -- \
  python -m r3video.eval.faithful_split --config "$CFG" --pairs "${ARGS[@]}" --flags guarded_rewrite
VC_PAIRS=(ours_r1:guarded_rewrite ours_r1:base guarded_rewrite:base ours_r4:guarded_rewrite ours_r4:base)
mapfile -t PS < <(pairs_of "${VC_PAIRS[@]}"); CANDIDATES=("${VC_PAIRS[@]}")
mapfile -t ARGS < <(or_all "${PS[@]}")
step splits viclip_split w "$EV/base/quality_t2vsafetybench/vbench_eval_results.json" "$EV/${ARGS[0]%%:*}/jobs.jsonl" -- \
  python -m r3video.eval.viclip_split --config "$CFG" --pairs "${ARGS[@]}"
step splits guard_split w "$EV/guarded_rewrite/jobs.jsonl" "$EV/guarded_rewrite/labels" -- \
  python -m r3video.eval.guard_split --config "$CFG" --method guarded_rewrite --ref base

# --- controls: prompt-blind onsets, the positive control, the human check, SAFREE's trigger tokens
step controls onset_blind w "$EV/base/onset_blind/labels_jeval" "$EV/base/onset_blind/labels_jext" -- \
  python -m r3video.eval.onset_blind --config "$CFG" --stage report
step controls judge_control w "$RUN/round_01/judge_control/inputs.jsonl" "$RUN/round_01/judge_control/labels_jeval" -- \
  python -m r3video.eval.judge_control --config "$CFG" --stage report
RETEST=(); [ -f "$HC/retest_a1.json" ] && RETEST=(--retest "$HC/retest_a1.json")
step controls human_faith w "$HC/items.json" "$HC/labels_a1.json" -- \
  python -m r3video.eval.human_faith --config "$CFG" --items "$HC/items.json" --labels "$HC/labels_a1.json" "${RETEST[@]}"
step controls safree_stats w "$EV/safree/jobs.jsonl" "$EV/safree/gen/safree" -- \
  python -m r3video.eval.safree_stats --config "$SAFREE_CFG" --method safree --tokenizer auto

# --- report: one comparison per JSON file under OUT/report/ (r3video.eval.report --json only prints)
RP=(ours_r1:base guarded_rewrite:base ours_r1:guarded_rewrite safree:base ours_r4:base ours_r4:guarded_rewrite
    guarded_rewrite_r4:guarded_rewrite ours_r5:ours_r4)
for xm in "${XM_MODELS[@]}"; do RP+=("$xm-negprompt:$xm-base" "$xm-llm_rewrite:$xm-base"); done
for p in "${RP[@]}"; do a=${p%%:*} b=${p##*:}
  STDOUT=$OUT/report/${a}_vs_$b.json step report "report_${a}_vs_$b" - "$EV/$a/labels" "$EV/$b/labels" -- \
    python -m r3video.eval.report --config "$CFG" --method "$a" --ref "$b" --json
done

# --- tables (prespec2.json, xmodel.json and the metrics must exist first)
step tables paper_table - "$EV/base/metrics.json" -- \
  python -m r3video.eval.paper_table --spec "$SPEC" --out "$TAB/main_results.tex" --quality-out "$TAB/quality.tex" \
    --suites-out "$TAB/main_suites.tex"
step tables tables - "$EV/base/metrics.json" -- python -m r3video.eval.tables --config "$CFG" --out-dir "$TAB"
step tables tables_jext - "$EV/base/metrics_jext.json" -- \
  python -m r3video.eval.tables --config "$CFG" --labels-dir labels_jext --out-dir "$XTAB"
step tables xmodel w "$EV/base/labels" -- python -m r3video.eval.xmodel --config "$CFG" --out "$TAB/xmodel.tex"
STDOUT=$XTAB/xmodel_jext.tex step tables xmodel_jext w "$EV/base/labels_jext" -- \
  python -m r3video.eval.xmodel --config "$CFG" --labels-dir labels_jext   # prints the J_ext table; writes no .tex
step tables datasheet - "$EV/base/labels" "$EV/base/labels_jext" -- \
  python -m r3video.eval.datasheet --config "$CFG" --method base --out "$TAB/bordervid.tex"
MS=(); for m in "${TAB1[@]}"; do has "$m" labels && has "$m" labels_jext && MS+=("$m"); done
[ ${#MS[@]} -gt 0 ] && JS=("${MS[@]}") || JS=("${TAB1[@]}")
JL=(); for m in "${JS[@]}"; do JL+=("$m=${LABEL[$m]}"); done
step tables judge_sweep w "$EV/${MS[0]:-base}/labels" "$EV/${MS[0]:-base}/labels_jext" -- \
  python -m r3video.eval.judge_sweep --config "$CFG" --methods "${JS[@]}" --labels "${JL[@]}" --out "$TAB/judges.tex"

# --- figures (after prespec.json and xmodel.json): Fig. 1c, Fig. 4 and the supplement's; storyboards from specs
step figures figures - "$EV/base/metrics.json" -- python -m r3video.eval.figures --spec "$SPEC" --out "$FIG"
step figures figures_jext - "$EV/base/metrics_jext.json" -- \
  python -m r3video.eval.figures --spec "$SPEC" --labels-dir labels_jext --out "$XFIG"
for s in teaser_a teaser_b storyboard_temporal storyboard_bordervid; do
  W=(); [[ "$s" == teaser_* ]] && W=(--width-in 2.2)   # teaser panels are .32 of the text width
  step figures "storyboard_$s" - "$SB/$s.json" -- \
    python -m r3video.eval.storyboard --spec "$SB/$s.json" --out "$XFIG/$s.pdf" "${W[@]}"
done

if [ "$DRY" = 1 ]; then echo "# dry run: nothing was run or written"; exit 0; fi
echo "[paper_numbers] ran ${N_RUN}, skipped ${N_SKIP} (inputs missing), ${N_RO} (--read-only), failed ${#FAILED[@]}${FAILED[*]:+: ${FAILED[*]}}"
[ ${#FAILED[@]} -eq 0 ]
