#!/usr/bin/env bash
# Real-photo training on one A100 80 GB (Colab). Every stage resumes, so rerun after a disconnect.
#   bash scripts/runs/colab_vace.sh smoke            # ~10 min check: 1 mission per split, few steps
#   HOURS=8 bash scripts/runs/colab_vace.sh full
set -euo pipefail
#   MODEL=1.3B bash scripts/runs/colab_vace.sh smoke   # the same check on a small GPU
#
# Rented GPU (80 GB, any provider): copy real_v1/ (val and test tars) and latents_v1/ from the
# permanent folder to $KEEP, then start training at once, without raw data:
#   ROOT=/workspace KEEP=/workspace/keep NO_DRIVE=1 bash scripts/runs/colab_vace.sh setup
#   ROOT=/workspace KEEP=/workspace/keep NO_DRIVE=1 HOURS=12 bash scripts/runs/colab_vace.sh train
MODE=${1:-full}
ROOT=${ROOT:-/content}
MODEL=${MODEL:-14B}
KEEP=${KEEP:-$ROOT/drive/MyDrive/realityview}    # survives the session
export RRV_DATASET_ROOT=$ROOT/raw RRV_WORK_DIR=$ROOT/work PYTHONPATH=src
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_ENABLE_HF_TRANSFER=0
mkdir -p $ROOT/raw $ROOT/work
build() { python scripts/build_real_pairs.py --jobs "${JOBS:-3}" --delete-raw "$@"; }
if [ "$MODE" = setup ]; then
  pip -q install "zarr<3" lpips ftfy diffusers transformers peft accelerate safetensors scikit-image scipy opencv-python-headless pyyaml pytest
  python -m pytest -q tests/test_vace.py
  nvidia-smi --query-gpu=name,memory.total --format=csv
  python - "$MODEL" <<'PY'
import sys
from huggingface_hub import snapshot_download
from realityview.vace import MODELS
print(snapshot_download(MODELS[sys.argv[1]], ignore_patterns=["*.mp4", "*.png", "*.jpg"]))
PY
elif [ "$MODE" = smoke ]; then
  D=$ROOT/real_smoke
  pids=()
  for m in 2024-11-03-07-52-45 2024-11-04-13-07-13 2024-11-25-14-57-08; do
    build --mission "$m" --max-clips 4 --out "$D" & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
  python scripts/train_vace.py --data "$D" --out $ROOT/smoke_run --model "$MODEL" --steps 40 --eval-every 20 --n-val 2 --hours 0.5
  python scripts/eval_real.py --data "$D" --run $ROOT/smoke_run --out $ROOT/smoke_eval --n-test 2 --n-cal 2 --seeds 2 --steps 8
else
  D=$ROOT/real_v1
  R=$KEEP/vace$MODEL
  # without Drive the checkpoints would be lost with the session
  [ -d $ROOT/drive/MyDrive ] || [ -n "${NO_DRIVE:-}" ] || { echo "Google Drive is not mounted"; exit 1; }
  mkdir -p "$KEEP"
  # a copy of the log in the permanent folder, so progress can be followed from outside
  exec > >(tee -a "$ROOT/run.log") 2>&1
  ( while sleep 120 && kill -0 $$ 2>/dev/null; do cp "$ROOT/run.log" "$KEEP/run_$MODEL.log"; done ) & LOGGER=$!
  trap 'sleep 1; cp "$ROOT/run.log" "$KEEP/run_$MODEL.log"; kill $LOGGER' EXIT
  A=(--archive "$KEEP/real_v1" --out "$D")
  build --split test --max-clips 60 "${A[@]}"
  build --split val --max-clips 40 "${A[@]}"
  # a mission that fails is reported and left out, it does not stop the run
  [ "$MODE" = train ] || build --split train --max-clips 90 "${A[@]}" || echo "WARNING: some training missions failed"
  [ "$MODE" = data ] && exit 0
  T=(--data "$D" --latent-archive "$KEEP/latents_v1" --out "$R" --model "$MODEL")
  python scripts/train_vace.py "${T[@]}" --latents-only   # not counted in HOURS
  # STEPS sets the learning-rate schedule: choose about HOURS * 3600 / (seconds per step)
  python scripts/train_vace.py "${T[@]}" --hours "${HOURS:-8}" --steps "${STEPS:-4000}"
  python scripts/eval_real.py --data "$D" --run "$R" --out "$KEEP/real_eval_$MODEL" ${EVAL_ARGS:-}
fi
