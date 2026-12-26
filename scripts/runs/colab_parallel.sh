#!/usr/bin/env bash
# Keeps the GPU busy: training starts on the missions that are ready, while the others are still
# being built and encoded. Takes over from colab_auto.sh once its model check has passed.
# After a disconnect run the same command again: it continues from the plan and the checkpoint.
#   HOURS=20 bash scripts/runs/colab_parallel.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-/content} PYTHONWARNINGS=ignore PYTHONPATH=src
export KEEP=${KEEP:-$ROOT/drive/MyDrive/realityview}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
HOURS=${HOURS:-20}; PLAN=$KEEP/plan.txt; D=$ROOT/real_v1; POLL=${POLL:-10}
[ -d "$KEEP" ] || { echo "no permanent folder $KEEP (is Drive mounted?)"; exit 1; }
mkdir -p "$KEEP/logs"
( while sleep 60 && kill -0 $$ 2>/dev/null; do cp $ROOT/*.log "$KEEP/logs/"; done ) & LOGGER=$!
trap 'cp $ROOT/*.log "$KEEP/logs/"; kill $LOGGER' EXIT
# the builder itself, seen in one of two looks: it restarts between the splits
building() { pgrep -f "build_real_pairs.py.*--split" >/dev/null || { sleep 3; pgrep -f "build_real_pairs.py.*--split" >/dev/null; }; }
say() { echo "$(date +%T) $*"; }

if [ ! -f "$PLAN" ]; then
  say "waiting for the model check"
  until grep -qE "check passed|FAILED for 1.3B" $ROOT/auto.log 2>/dev/null; do
    sleep $POLL; pgrep -f runs/colab_auto.sh >/dev/null || grep -q "check passed" $ROOT/auto.log || { say "the check stopped, see auto.log"; exit 1; }
  done
  L=$(grep "check passed" $ROOT/auto.log | tail -1); [ -n "$L" ] || { say "no model passed the check"; exit 1; }
  pkill -f "runs/colab_vace.sh full"; pkill -f runs/colab_auto.sh   # its data build keeps running
  M=$(echo "$L" | sed -E 's/.*passed: ([^,]+),.*/\1/'); SEC=$(echo "$L" | sed -E 's/.*, ([0-9.]+) s per step.*/\1/')
  echo "$M $(python -c "print(int($HOURS * 3600 * 0.88 / $SEC))")" > "$PLAN"
fi
read -r MODEL STEPS < "$PLAN"
say "plan: $MODEL, $STEPS steps, at most $HOURS h"
R=$KEEP/vace$MODEL
# up to three rounds: a mission can fail because another process had filled the GPU
complete() { [ "$(ls "$KEEP/real_v1" | grep -c 'tar$')" -ge 28 ]; }
( for i in 1 2 3; do
    while building; do sleep $POLL; done
    bash scripts/runs/colab_vace.sh data >> $ROOT/data.log 2>&1
    complete && break
  done ) & DATA=$!
T=(--data "$D" --latent-archive "$KEEP/latents_v1" --out "$R" --model "$MODEL")
mkdir -p "$R"; [ -f "$R/text.pt" ] || cp "$ROOT/check_$MODEL/text.pt" "$R/" 2>/dev/null
python scripts/train_vace.py "${T[@]}" --grow --hours "$HOURS" --steps "$STEPS" >> $ROOT/train.log 2>&1 & TRAIN=$!
sleep $((POLL * 6))   # the restore of finished latents must not run twice at the same moment
python scripts/train_vace.py "${T[@]}" --follow >> $ROOT/latents.log 2>&1 &
wait $TRAIN; C=$?; say "training ended with code $C"
[ $C = 0 ] || exit $C
wait $DATA; complete || say "WARNING: missions are missing, see data.log"
[ "$MODEL" = 14B ] && E="--n-test 20 --n-cal 8 --n-select 4 --seeds 3" || E=""
python scripts/eval_real.py --data "$D" --run "$R" --out "$KEEP/real_eval_$MODEL" $E > $ROOT/eval.log 2>&1
say "ALL DONE, code $?"
