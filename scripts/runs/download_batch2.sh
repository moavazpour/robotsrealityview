#!/bin/bash
# Batch 2: 20 more training missions (none recorded on the val days 2024-11-04 / 2024-11-25),
# downloaded with 6 parallel curls; watch_missions.sh processes + QAs each one as it lands.
# Live view: .venv/bin/python scripts/download_status.py --missions-file scripts/runs/batch2_missions.txt
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
setsid -f .venv/bin/python scripts/download_missions.py --workers 6 \
    --missions $(cat scripts/runs/batch2_missions.txt) >> logs/download_batch2.log 2>&1 < /dev/null
setsid -f scripts/watch_missions.sh 32 >> logs/watch_missions.log 2>&1 < /dev/null
