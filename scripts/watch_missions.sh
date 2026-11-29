#!/bin/bash
# Process + QA every mission as soon as its download is complete.
# A mission is ready when download_missions.py wrote <mission>/.rrv_download_done;
# it is done when datasets/chase_v0/<mission>/qa.json exists.
# Stops after --target missions have a qa.json (default 12).
#
# Usage (on the server, from the repo root):
#   setsid scripts/watch_missions.sh 12 >> logs/watch_missions.log 2>&1 < /dev/null &
set -u
TARGET=${1:-12}
ROOT=${RRV_DATASET_ROOT:-$HOME/dataset/grand_tour}
cd "$(dirname "$0")/.."
while true; do
  for marker in "$ROOT"/*/.rrv_download_done; do
    [ -e "$marker" ] || continue
    m=$(basename "$(dirname "$marker")")
    if [ ! -f "datasets/chase_v0/$m/qa.json" ]; then
      echo "$(date '+%F %T') processing $m"
      .venv/bin/python scripts/process_mission.py "$m" | tail -1
      echo "$(date '+%F %T') finished $m"
    fi
  done
  n=$(ls datasets/chase_v0/*/qa.json 2>/dev/null | wc -l)
  if [ "$n" -ge "$TARGET" ]; then
    echo "$(date '+%F %T') all $n missions processed"
    exit 0
  fi
  sleep 120
done
