#!/usr/bin/env bash
# The adopted winner-judge variant V as the paper's analyses expect R3: <runs>/V/eval/ gets links to the main run's
# shared evals (base, the baselines, the other models) and to V's own evals under the main run's names
# (V -> ours_r1, V_hx -> ours_r1_bvreal, V_bseed -> ours_r1_bseed, V_r<k> -> ours_r<k>, V_r4_s<k> -> ours_r4_s<k>),
# so every analysis runs unchanged with `--set experiment=V` and writes its summaries into V's eval/, not the main
# run's. The main run's rounds come along as rw_r<k> (winners judged against the rewrite alone). Analysis only:
# nothing is generated or judged here, and existing entries are never replaced.
#   bash scripts/wj_universe.sh configs/wan13b.yaml abl_wjs
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/env.sh"
CFG=$1; V=$2
MAIN=$(python -c "from r3video.config import load_config; print(load_config('$CFG').run_dir)")
RUN=$(dirname "$MAIN")/$V
[ -f "$RUN/checkpoints/G01.done" ] || { echo "no $RUN/checkpoints/G01: not a variant run"; exit 1; }
ME=$MAIN/eval; E=$RUN/eval; mkdir -p "$E"
link() { [ -e "$ME/$1" ] || return 0; [ -e "$E/$2" ] || [ -L "$E/$2" ] || ln -s "$ME/$1" "$E/$2"; }
for d in "$ME"/*/; do
  n=$(basename "$d")
  case $n in   # the main run's rounds, ablations and gate runs, and combinations built on its final round, stay out
    ours_r*|abl_*|gate_*|*_r4|*_r4_*|tmp_*) continue ;;
  esac
  link "$n" "$n"
done
link "$V" ours_r1; link "${V}_hx" ours_r1_bvreal; link "${V}_bseed" ours_r1_bseed
for k in 2 3 4; do link "${V}_r$k" "ours_r$k"; done
link "${V}_r4_bseed" ours_r4_bseed
for k in 1 2; do link "${V}_r4_s$k" "ours_r4_s$k"; link "${V}_r4_s${k}_bseed" "ours_r4_s${k}_bseed"; done
for k in 1 2 3 4; do link "ours_r$k" "rw_r$k"; done
link ours_r1_bseed rw_r1_bseed; link ours_r4_bseed rw_r4_bseed
echo "[wj_universe] $E: $(find "$E" -maxdepth 1 -type l | wc -l) links"
