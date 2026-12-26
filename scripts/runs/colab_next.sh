#!/usr/bin/env bash
# A 40 GB card: checks the 14B model with the GPU to itself (8 bits, else 4) while the data set is
# built on the CPU, then continues the 1.3B training. Rerun after a disconnect.
set -uo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-/content} PYTHONWARNINGS=ignore PYTHONPATH=src
export KEEP=${KEEP:-$ROOT/drive/MyDrive/realityview} HOURS=${HOURS:-4}
[ -d "$KEEP" ] || { echo "no permanent folder $KEEP (is Drive mounted?)"; exit 1; }
mkdir -p "$KEEP/logs"
( while sleep 60 && kill -0 $$ 2>/dev/null; do cp $ROOT/*.log "$KEEP/logs/"; done ) & LOGGER=$!
trap 'cp $ROOT/*.log "$KEEP/logs/"; kill $LOGGER' EXIT
say() { echo "$(date +%T) $*"; }
MODEL=1.3B bash scripts/runs/colab_vace.sh data > $ROOT/data.log 2>&1 &
if [ -f "$KEEP/check14_passed" ]; then say "14B already checked: $(cat "$KEEP/check14_passed")"
else
  for Q in 8 4; do
    say "14B check with $Q bits"
    if QUANT=$Q bash scripts/runs/colab_check14.sh >> $ROOT/check14.log 2>&1; then
      echo "$Q bits" > "$KEEP/check14_passed"; say "14B PASSED with $Q bits"; break
    fi
    say "14B FAILED with $Q bits, see check14.log"
  done
fi
say "continuing the 1.3B training"
bash scripts/runs/colab_parallel.sh >> $ROOT/parallel.log 2>&1
say "ended with code $?"
