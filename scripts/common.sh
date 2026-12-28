# Shared helpers for run_round.sh / run_eval.sh. Source, don't execute.
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | wc -l)}
GPU_LIST=${GPU_LIST:-$(seq -s, 0 $((NGPU - 1)))}
IFS=',' read -r -a GPUS <<< "$GPU_LIST"
NGPU=${#GPUS[@]}

cfg_get() {  # cfg_get CONFIG dotted.key
  python -c "from r3video.config import load_config; print(load_config('$1').get_path('$2'))"
}

# sharded LOGDIR NAME module args...  -> one process per GPU, fails if any shard fails
sharded() {
  local logdir=$1 name=$2; shift 2
  mkdir -p "$logdir"
  local pids=() i=0
  for g in "${GPUS[@]}"; do
    CUDA_VISIBLE_DEVICES=$g python -m "$@" --shard $i --num-shards $NGPU > "$logdir/${name}_$i.log" 2>&1 &
    pids+=($!); i=$((i + 1))
  done
  local fail=0
  for p in "${pids[@]}"; do wait "$p" || fail=1; done
  if [ $fail -ne 0 ]; then echo "FAILED: $name (see $logdir/${name}_*.log)"; exit 1; fi
  echo "done: $name"
}

nonempty() { [ -f "$1" ] && [ -s "$1" ]; }
