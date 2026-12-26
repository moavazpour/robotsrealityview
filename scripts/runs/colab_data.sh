#!/usr/bin/env bash
# Only the data set, for a small GPU: builds the missing missions and, with enough memory, their
# latents. No training. Rerun after a disconnect: finished missions are restored from Drive.
set -uo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-/content} PYTHONWARNINGS=ignore PYTHONPATH=src
export KEEP=${KEEP:-$ROOT/drive/MyDrive/realityview} MODEL=1.3B
[ -d "$KEEP" ] || { echo "no permanent folder $KEEP (is Drive mounted?)"; exit 1; }
mkdir -p "$KEEP/logs"
( while sleep 60 && kill -0 $$ 2>/dev/null; do cp $ROOT/*.log "$KEEP/logs/"; done ) & LOGGER=$!
trap 'cp $ROOT/*.log "$KEEP/logs/"; kill $LOGGER' EXIT
RAM=${RAM:-$(free -g | awk 'NR==2 {print $2}')}
export JOBS=1; [ "$RAM" -ge 40 ] && JOBS=3
echo "$(date +%T) $RAM GB of memory -> $JOBS missions at a time"
bash scripts/runs/colab_vace.sh data > $ROOT/data.log 2>&1 & DATA=$!
if [ "$RAM" -ge 40 ] && [ -f "$KEEP/vace1.3B/text.pt" ]; then
  python scripts/train_vace.py --data "$ROOT/real_v1" --latent-archive "$KEEP/latents_v1" --out "$KEEP/vace1.3B" --model 1.3B --follow > $ROOT/latents.log 2>&1 & LAT=$!
fi
wait $DATA; echo "$(date +%T) data ended with code $?"
[ -z "${LAT:-}" ] || { wait $LAT; echo "$(date +%T) latents ended with code $?"; }
echo "$(date +%T) missions in Drive: $(ls "$KEEP/real_v1" | grep -c 'tar$') of 28, latents: $(ls "$KEEP/latents_v1" | grep -c 'tar$') of 26"
