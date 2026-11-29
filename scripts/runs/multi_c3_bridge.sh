#!/bin/bash
# Run C3: bridge flow from the warp prior to the target (train_multi.py --bridge); 2 whole missions held out
# (no GNSS overlap with any train mission, see scripts/mission_overlap.py).
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec .venv/bin/python scripts/train_multi.py --name multi_c3_bridge --warp --bridge \
  --train 2024-10-01-11-47-44 2024-10-01-12-00-49 2024-11-02-17-10-25 2024-11-03-07-52-45 \
          2024-11-11-12-07-40 2024-11-14-11-17-02 2024-11-15-10-16-35 2024-11-18-12-05-01 \
          2024-12-03-13-15-38 2024-12-09-09-34-43 \
  --val 2024-11-04-10-57-34 2024-11-25-14-57-08 \
  --steps 40000 --eval-every 2000 --ckpt-every 10000 "$@"
