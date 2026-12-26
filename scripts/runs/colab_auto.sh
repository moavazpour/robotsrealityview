#!/usr/bin/env bash
# One command for a Colab GPU, unattended: builds the data set and, at the same time, checks every
# stage with the largest model that fits; then trains and evaluates. Falls back to the 1.3B model
# if the 14B check fails. Rerun after a disconnect: finished work is restored from Drive.
#   HOURS=8 bash scripts/runs/colab_auto.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-/content} HOURS=${HOURS:-8} PYTHONWARNINGS=ignore PYTHONPATH=src
export KEEP=${KEEP:-$ROOT/drive/MyDrive/realityview}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -d "$KEEP" ] || { echo "no permanent folder $KEEP (is Drive mounted?)"; exit 1; }
RUN=scripts/runs/colab_vace.sh
mkdir -p "$KEEP/logs"
( while sleep 60 && kill -0 $$ 2>/dev/null; do cp $ROOT/*.log "$KEEP/logs/"; done ) & LOGGER=$!
trap 'cp $ROOT/*.log "$KEEP/logs/"; kill $LOGGER' EXIT

GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | awk '{print int($1/1000)}')
MODEL=1.3B; [ "$GB" -ge 70 ] && MODEL=14B
echo "$(date +%T) GPU ${GB} GB -> model $MODEL"

bash $RUN data > $ROOT/data.log 2>&1 & DATA=$!

check() {  # few clips of finished missions through training and evaluation; prints seconds per step
  local m=$1 d=$ROOT/check_data r=$ROOT/check_$1 k
  for k in 2024-11-03-07-52-45 2024-11-04-13-07-13 2024-11-04-10-57-34 2024-11-25-14-57-08; do
    [ -d "$d/$k" ] && continue
    until [ -f "$KEEP/real_v1/$k.tar" ]; do sleep 20; kill -0 $DATA 2>/dev/null || [ -f "$KEEP/real_v1/$k.tar" ] || return 1; done
    mkdir -p "$d" && tar xf "$KEEP/real_v1/$k.tar" -C "$d" && ls "$d/$k"/*.npz | tail -n +4 | xargs rm -f
  done
  rm -rf "$r"
  python scripts/train_vace.py --data "$d" --out "$r" --model "$m" --steps 20 --eval-every 20 --n-val 2 --hours 1 &&
    python scripts/eval_real.py --data "$d" --run "$r" --out "$KEEP/check_eval_$m" --n-test 2 --n-cal 2 --seeds 2 --steps 10
}
speed() { python -c "import json,sys; print([r['s_per_step'] for r in map(json.loads, open(sys.argv[1])) if 's_per_step' in r][-1])" "$1"; }

if ! check $MODEL > "$ROOT/check_$MODEL.log" 2>&1; then
  echo "$(date +%T) CHECK FAILED for $MODEL, see check_$MODEL.log"
  [ $MODEL = 1.3B ] && { kill $DATA; exit 1; }
  MODEL=1.3B
  check $MODEL > "$ROOT/check_$MODEL.log" 2>&1 || { echo "CHECK FAILED for 1.3B too"; kill $DATA; exit 1; }
fi
SEC=$(speed "$ROOT/check_$MODEL/log.jsonl")
STEPS=$(python -c "print(int($HOURS * 3600 * 0.9 / $SEC))")
echo "$(date +%T) check passed: $MODEL, $SEC s per step -> $STEPS steps in $HOURS h"
wait $DATA; echo "$(date +%T) data stage finished with code $?"
# sampling with the 14B model is slow: fewer test clips and seeds
[ $MODEL = 14B ] && EVAL_ARGS="--n-test 16 --n-cal 8 --n-select 4 --seeds 3" || EVAL_ARGS=""
export MODEL STEPS EVAL_ARGS
bash $RUN full > $ROOT/train.log 2>&1
echo "$(date +%T) ALL DONE, code $?"
