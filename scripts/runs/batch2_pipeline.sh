#!/bin/bash
# Unattended: batch-2 missions -> leakage check -> run C4 (C2 recipe on ~30 train missions) -> final eval.
#   1. wait until every mission in batch2_missions.txt has a qa.json (watch_missions.sh makes them)
#   2. GNSS overlap: drop any batch-2 mission whose track comes within 30 m of a val mission (> 1 %)
#   3. train C4 = C2 recipe (warp prior) on the 10 old + the kept batch-2 missions
#   4. evaluate C4 best.pt on the same 2 val missions with the setting chosen for C2
#      (frame-init warp, s 0.5, 6 steps), SD-VAE with demo videos + TAESD
# Log: logs/batch2_pipeline.log
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=src
PY=.venv/bin/python
VAL="2024-11-04-10-57-34 2024-11-25-14-57-08"
OLD="2024-10-01-11-47-44 2024-10-01-12-00-49 2024-11-02-17-10-25 2024-11-03-07-52-45 2024-11-11-12-07-40
     2024-11-14-11-17-02 2024-11-15-10-16-35 2024-11-18-12-05-01 2024-12-03-13-15-38 2024-12-09-09-34-43"
B2=$(cat scripts/runs/batch2_missions.txt)
log() { echo "$(date '+%F %T') $*"; }

log "1. waiting for batch-2 missions"
while true; do
  left=0
  for m in $B2; do [ -f datasets/chase_v0/$m/qa.json ] || left=$((left+1)); done
  [ $left -eq 0 ] && break
  if ! pgrep -f download_missions.py >/dev/null && ! pgrep -f process_mission.py >/dev/null; then
    # downloads ended; give watch_missions.sh one more cycle, then go on with what we have
    sleep 300
    left2=0; for m in $B2; do [ -f datasets/chase_v0/$m/qa.json ] || left2=$((left2+1)); done
    [ $left2 -eq $left ] && { log "  $left missions missing (download failed?), continuing without them"; break; }
  fi
  sleep 120
done
df -h / | tail -1

log "2. GNSS overlap check"
$PY scripts/mission_overlap.py > logs/mission_overlap_batch2.txt 2>&1
KEEP=$($PY - <<EOF
import json
from pathlib import Path
ov = json.load(open("outputs/mission_overlap.json"))
val = "$VAL".split()
keep = []
for m in "$B2".split():
    qa = Path(f"datasets/chase_v0/{m}/qa.json")
    if not qa.exists() or json.load(open(qa))["status"] == "FAIL":
        continue
    if not Path(f"datasets/chase_v0/{m}/features/warp_latents.npy").exists():
        continue
    o = ov.get(m, {}).get("overlap", {})
    # both directions: m near val, or val near m
    near = max([o.get(v, 0) for v in val] + [ov.get(v, {}).get("overlap", {}).get(m, 0) for v in val])
    if near > 0.01:
        continue
    keep.append(m)
print(" ".join(keep))
EOF
)
log "  kept batch-2 missions ($(echo $KEEP | wc -w)): $KEEP"

log "3. training C4"
$PY scripts/train_multi.py --name multi_c4_warp --warp --train $OLD $KEEP --val $VAL \
    --steps 50000 --eval-every 2000 --ckpt-every 10000 > logs/train_multi_c4_warp.log 2>&1
grep -q "^done:" logs/train_multi_c4_warp.log || { log "C4 crashed"; tail -20 logs/train_multi_c4_warp.log; exit 1; }
C4=runs/multi_c4_warp/checkpoints/best.pt
log "C4 finished; best.pt step $($PY -c "import torch;print(torch.load('$C4',map_location='cpu')['step'])")"

log "4. evaluation"
$PY scripts/evaluate.py --ckpt $C4 --val $VAL --video-seconds 180 --frame-init warp --s-warm 0.5 \
    --warm-steps 6 --cold-from-warp 0.5 --tag final 2>&1 | grep -E '^\{"psnr|wrote|Error'
$PY scripts/evaluate.py --ckpt $C4 --val $VAL --video-seconds 0 --frame-init warp --s-warm 0.5 \
    --warm-steps 6 --cold-from-warp 0.5 --decoder taesd --tag final_taesd 2>&1 | grep -E '^\{"psnr|wrote|Error'
log "ALL DONE"
