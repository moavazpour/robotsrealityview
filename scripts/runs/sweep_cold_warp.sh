#!/bin/bash
# Sweep: cold start from noise vs from the noised warp prior. Usage: sweep_cold_warp.sh <ckpt> <val mission>
cd "$(dirname "$0")/../.."
for c in 0 0.5 0.7 0.9; do
  .venv/bin/python scripts/evaluate.py --ckpt "$1" --val "$2" --max-frames 300 --video-seconds 0 \
    --cold-from-warp $c --tag "sweep_coldwarp/c$c" 2>/dev/null | grep '^{'
done
