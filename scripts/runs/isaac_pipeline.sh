#!/bin/bash
# Unattended Isaac pipeline (idempotent: safe to re-run after a reboot, it continues where it stopped).
#   1. while the generator runs: prepare finished episodes every 10 min (scripts/isaac_prep.py)
#   2. when ALL_DONE: final prep, stop the generator container (frees the GPU), train run isaac_c5
#      (resumes from last.pt), 3. evaluate best.pt on the held-out episodes with demo videos.
# After a reboot: the generator container restarts by itself; restart this script with
#   setsid -f bash ~/RobotsRealityView/scripts/runs/isaac_pipeline.sh < /dev/null > /dev/null 2>&1
cd ~/RobotsRealityView
exec >> logs/isaac_pipeline.log 2>&1
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
SRC=~/dataset/isaac_rv_v1
log() { echo "$(date '+%F %T') $*"; }
[ -f logs/isaac_pipeline.lock ] && kill -0 "$(cat logs/isaac_pipeline.lock)" 2>/dev/null && { log "already running"; exit 0; }
echo $$ > logs/isaac_pipeline.lock
log "pipeline start"
until [ -f $SRC/ALL_DONE ]; do
  $PY scripts/isaac_prep.py --src $SRC 2>&1 | grep -E "episodes|Error|Traceback"
  sleep 600
done
$PY scripts/isaac_prep.py --src $SRC 2>&1 | grep -E "episodes|Error|Traceback"
docker stop rrv_isaacgen rrv_isaacgen1 >/dev/null 2>&1
log "data ready: $(ls -d datasets/isaac_v1/*/features/DONE | wc -l) episodes; $(df -h / | tail -1 | awk '{print $4}') free"
if ! grep -q "^done:" logs/train_isaac_c5.log 2>/dev/null; then
  R=""; [ -f runs/isaac_c5/checkpoints/last.pt ] && R="--resume"
  log "training isaac_c5 $R"
  $PY scripts/train_multi.py --name isaac_c5 --ds-root datasets/isaac_v1 --split-from-info --n-val 8 --warp \
      --steps 60000 --eval-every 2000 --ckpt-every 10000 $R >> logs/train_isaac_c5.log 2>&1
  grep -q "^done:" logs/train_isaac_c5.log || { log "training crashed"; rm -f logs/isaac_pipeline.lock; exit 1; }
fi
if [ ! -f outputs/eval/isaac_c5/final/results.json ]; then
  log "evaluation"
  $PY scripts/isaac_eval.py --ckpt runs/isaac_c5/checkpoints/best.pt --video-seconds 30 --tag final 2>&1 | grep -E "^\{|SUMMARY|Error"
  $PY scripts/isaac_eval.py --ckpt runs/isaac_c5/checkpoints/best.pt --video-seconds 0 --decoder taesd --tag final_taesd 2>&1 | grep -E "SUMMARY|Error"
fi
log "ALL DONE"
rm -f logs/isaac_pipeline.lock
