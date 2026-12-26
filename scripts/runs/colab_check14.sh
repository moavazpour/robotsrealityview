#!/usr/bin/env bash
# Does the 14B model train on this card with quantised frozen weights? A few steps and two test clips.
#   QUANT=8 bash scripts/runs/colab_check14.sh
set -uo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-/content} PYTHONWARNINGS=ignore PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
KEEP=${KEEP:-$ROOT/drive/MyDrive/realityview}; QUANT=${QUANT:-8}
D=$ROOT/check_data14; R=$ROOT/check_14B_q$QUANT
[ -d "$KEEP" ] || { echo "no permanent folder $KEEP (is Drive mounted?)"; exit 1; }
mkdir -p "$KEEP/logs"
( while sleep 60 && kill -0 $$ 2>/dev/null; do cp "$ROOT/check14.log" "$KEEP/logs/"; done ) & L=$!
trap 'cp "$ROOT/check14.log" "$KEEP/logs/"; kill $L' EXIT
pip -q install bitsandbytes
for k in 2024-11-03-07-52-45 2024-11-04-13-07-13 2024-11-04-10-57-34 2024-11-25-14-57-08; do
  [ -d "$D/$k" ] || { mkdir -p "$D"; tar xf "$KEEP/real_v1/$k.tar" -C "$D"; ls "$D/$k"/*.npz | tail -n +4 | xargs rm -f; }
done
rm -rf "$R"
python scripts/train_vace.py --data "$D" --cache "$ROOT/check_latents14" --out "$R" --model 14B --quant "$QUANT" \
    --max-oom 3 --steps 20 --eval-every 20 --n-val 2 --sample-every 20 --n-sample 2 --hours 1 &&
  python scripts/eval_real.py --data "$D" --run "$R" --quant "$QUANT" --out "$KEEP/check_eval_14B_q$QUANT" --n-test 2 --n-cal 2 --seeds 2 --steps 10
C=$?; echo "$(date +%T) 14B check with $QUANT bits ended with code $C"; exit $C
