#!/bin/bash
# Wait until all 12 missions passed QA (PASS or WARN) (and nothing is still processing), then start run C.
cd "$(dirname "$0")/../.."
while true; do
  pass=$(grep -lE '"status": "(PASS|WARN)"' datasets/chase_v0/*/qa.json 2>/dev/null | wc -l)
  busy=$(pgrep -fc "scripts/process_[m]ission.py")
  [ "$pass" -ge 12 ] && [ "$busy" -eq 0 ] && break
  sleep 60
done
echo "$(date '+%F %T') all missions PASS/WARN -> starting run C"
exec scripts/runs/multi_c_s.sh
