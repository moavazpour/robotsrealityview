#!/bin/bash
# Data-scaling run A: DiT-S on 3 train missions, mission 2024-11-04-10-57-34 held out for validation.
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec .venv/bin/python scripts/train_multi.py --name multi3_s \
  --train 2024-10-01-11-47-44 2024-11-02-17-10-25 2024-11-03-07-52-45 \
  --val 2024-11-04-10-57-34 --steps 20000 --eval-every 1000 "$@"
