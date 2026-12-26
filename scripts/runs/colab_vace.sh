#!/usr/bin/env bash
# Real-photo training on one A100 80 GB (Colab). Every stage resumes, so rerun after a disconnect.
#   bash scripts/runs/colab_vace.sh smoke            # ~10 min check: 1 mission per split, few steps
#   HOURS=8 bash scripts/runs/colab_vace.sh full
set -euo pipefail
#   MODEL=1.3B bash scripts/runs/colab_vace.sh smoke   # the same check on a small GPU
MODE=${1:-full}
MODEL=${MODEL:-14B}
KEEP=${KEEP:-/content/drive/MyDrive/realityview}    # survives the session
export RRV_DATASET_ROOT=/content/raw RRV_WORK_DIR=/content/work PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_ENABLE_HF_TRANSFER=0
mkdir -p /content/raw /content/work
build() { python scripts/build_real_pairs.py --jobs 3 --delete-raw "$@"; }
if [ "$MODE" = smoke ]; then
  D=/content/real_smoke
  pids=()
  for m in 2024-11-03-07-52-45 2024-11-04-13-07-13 2024-11-25-14-57-08; do
    build --mission "$m" --max-clips 4 --out "$D" & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  python scripts/train_vace.py --data "$D" --out /content/smoke_run --model "$MODEL" --steps 40 --eval-every 20 --n-val 2 --hours 0.5
  python scripts/eval_real.py --data "$D" --run /content/smoke_run --out /content/smoke_eval --n-test 2 --n-cal 2 --seeds 2 --steps 8
else
  D=/content/real_v1
  R=$KEEP/vace$MODEL
  # without Drive the checkpoints would be lost with the session
  [ -d /content/drive/MyDrive ] || [ -n "${NO_DRIVE:-}" ] || { echo "Google Drive is not mounted"; exit 1; }
  mkdir -p "$KEEP"
  A=(--archive "$KEEP/real_v1" --out "$D")
  build --split test --max-clips 60 "${A[@]}"
  build --split val --max-clips 40 "${A[@]}"
  # a mission that fails is reported and left out, it does not stop the run
  build --split train --max-clips 90 "${A[@]}" || echo "WARNING: some training missions failed"
  python scripts/train_vace.py --data "$D" --latent-archive "$KEEP/latents_v1" --out "$R" --model "$MODEL" --hours "${HOURS:-8}"
  python scripts/eval_real.py --data "$D" --run "$R" --out "$KEEP/real_eval_$MODEL"
fi
