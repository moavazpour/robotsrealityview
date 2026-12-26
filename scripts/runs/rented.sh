#!/usr/bin/env bash
# The 14B run on a rented GPU with 80 GB or more. Every stage can be repeated.
#   bash scripts/runs/rented.sh setup   # packages, tests, model weights
#   rclone config                       # once, by hand: a remote "gdrive", scope drive.readonly
#   bash scripts/runs/rented.sh pull    # latents and test clips from Drive
#   bash scripts/runs/rented.sh check   # 20 steps and 2 test clips: memory, speed, first images
#   HOURS=20 STEPS=3000 bash scripts/runs/rented.sh train   # detached, survives a closed connection
#   bash scripts/runs/rented.sh status
set -euo pipefail
cd "$(dirname "$0")/../.."
export ROOT=${ROOT:-/workspace} NO_DRIVE=1 MODEL=${MODEL:-14B} PYTHONPATH=src PYTHONWARNINGS=ignore
export KEEP=${KEEP:-$ROOT/keep} HF_HOME=${HF_HOME:-$ROOT/hf} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
SRC=${SRC:-gdrive:realityview}
mkdir -p "$KEEP/real_v1" "$KEEP/latents_v1" "$KEEP/logs"
case ${1:-} in
setup)
  command -v rclone >/dev/null || { apt-get -qq update && apt-get -qq install -y rclone; }
  bash scripts/runs/colab_vace.sh setup ;;
pull)
  rclone copy "$SRC/latents_v1" "$KEEP/latents_v1" --transfers 8 --progress
  # photos are needed only for validation and test; training uses the latents
  for m in $(python -c "from realityview.splits import SPLITS as s; print(*s['val'], *s['test'])"); do
    rclone copy "$SRC/real_v1/$m.tar" "$KEEP/real_v1" --progress
  done
  echo "latents: $(ls "$KEEP/latents_v1" | grep -c 'tar$') of 26, photo missions: $(ls "$KEEP/real_v1" | grep -c 'tar$') of 4" ;;
check)
  D=$ROOT/check_data; C=$ROOT/check_data_latents; R=$ROOT/check_$MODEL
  mkdir -p "$D" "$C"; rm -rf "$R"
  read -r V T1 T2 TR < <(python -c "
import os
from realityview.splits import SPLITS as s
have = [m for m in s['train'] if os.path.exists(os.environ['KEEP'] + f'/latents_v1/{m}.tar')]
print(s['val'][0], *s['test'][:2], have[0])")
  for m in "$V" "$T1" "$T2"; do [ -d "$D/$m" ] || { tar xf "$KEEP/real_v1/$m.tar" -C "$D"; ls "$D/$m"/*.npz | tail -n +4 | xargs rm -f; }; done
  for m in "$V" "$TR"; do [ -d "$C/$m" ] || tar xf "$KEEP/latents_v1/$m.tar" -C "$C"; done
  python scripts/train_vace.py --data "$D" --cache "$C" --out "$R" --model "$MODEL" --steps 20 --eval-every 20 --sample-every 20 --n-sample 2 --n-val 2 --hours 1
  python scripts/eval_real.py --data "$D" --run "$R" --out "$KEEP/check_eval_$MODEL" --n-test 2 --n-cal 2 --seeds 2 --steps 20 ;;
train)
  pgrep -f "colab_vace.sh train" >/dev/null && { echo "already running"; exit 0; }
  EVAL_ARGS=${EVAL_ARGS:---n-test 40 --n-cal 12 --n-select 6 --seeds 4} \
    nohup setsid bash scripts/runs/colab_vace.sh train > "$KEEP/logs/train.log" 2>&1 < /dev/null &
  sleep 2; echo started ;;
status)
  nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
  tail -n 8 "$KEEP/logs/train.log" | cut -c1-200; ls -la "$KEEP/vace$MODEL" | tail -n 8 ;;
*) sed -n 2,10p "$0"; exit 1 ;;
esac
