#!/bin/bash
# Add the 5 Alphasense colour cameras (images + timestamps) to every already processed mission.
# Live view: .venv/bin/python scripts/download_status.py --missions-file scripts/runs/alphasense_missions.txt --alphasense-only
cd "$(dirname "$0")/../.."
export PYTHONPATH=src
setsid -f .venv/bin/python scripts/download_missions.py --workers 6 --alphasense-only \
    --missions $(cat scripts/runs/alphasense_missions.txt) >> logs/download_alphasense.log 2>&1 < /dev/null
