#!/bin/bash
# Warm-start parameter sweep on a 300-frame stretch of a val mission. Usage: sweep_warm.sh <ckpt> <val mission>
cd "$(dirname "$0")/../.."
for s in 0.5 0.7 0.9; do for k in 3 6; do
  .venv/bin/python scripts/evaluate.py --ckpt "$1" --val "$2" --max-frames 300 --video-seconds 0 \
    --s-warm $s --warm-steps $k --tag "sweep/s${s}_k${k}" 2>/dev/null | grep '^{'
done; done
