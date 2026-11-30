#!/bin/bash
# Unattended Isaac pipeline (idempotent: safe to re-run after a reboot, it continues where it stopped).
#   1. while the generators run: prepare finished episodes every 10 min (scripts/isaac_prep.py)
#   2. when ALL_DONE: final prep, stop the generator containers (frees the GPU)
#   3. dataset audit + health check (scripts/isaac_health.py); NOT healthy -> stop here, no training
#   4. train run isaac_c5 (resumes from last.pt)   5. evaluate best.pt on the held-out episodes + demo videos
# After a reboot: start the generators (bash isaac/run_generator.sh 0 2; bash isaac/run_generator.sh 1 2 12g)
# and this script:  setsid -f bash ~/RobotsRealityView/scripts/runs/isaac_pipeline.sh < /dev/null > /dev/null 2>&1
cd ~/RobotsRealityView
exec >> logs/isaac_pipeline.log 2>&1
export PYTHONPATH=src PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
SRC=~/dataset/isaac_rv_v1
STEPS=${STEPS:-50000}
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
if [ ! -f logs/isaac_health_ok ]; then
  $PY scripts/isaac_audit.py > /dev/null 2>&1
  if $PY scripts/isaac_health.py > logs/isaac_health.log 2>&1; then
    log "health check: HEALTHY ($(grep -E '^episodes' logs/isaac_health.log))"; touch logs/isaac_health_ok
  else
    log "health check: NOT HEALTHY, training not started (see logs/isaac_health.log)"
    rm -f logs/isaac_pipeline.lock; exit 1
  fi
fi
if ! grep -q "^done:" logs/train_isaac_c5.log 2>/dev/null; then
  R=""; [ -f runs/isaac_c5/checkpoints/last.pt ] && R="--resume"
  log "training isaac_c5 $STEPS steps $R"
  $PY scripts/train_multi.py --name isaac_c5 --ds-root datasets/isaac_v1 --split-from-info --n-val 8 --warp \
      --steps $STEPS --eval-every 2500 --ckpt-every 10000 $R >> logs/train_isaac_c5.log 2>&1
  grep -q "^done:" logs/train_isaac_c5.log || { log "training crashed"; rm -f logs/isaac_pipeline.lock; exit 1; }
fi
if [ ! -f outputs/eval/isaac_c5/final/results.json ]; then
  log "evaluation"
  $PY scripts/isaac_eval.py --ckpt runs/isaac_c5/checkpoints/best.pt --video-seconds 30 --tag final 2>&1 | grep -E "^\{|SUMMARY|Error"
  $PY scripts/isaac_eval.py --ckpt runs/isaac_c5/checkpoints/best.pt --video-seconds 0 --decoder taesd --tag final_taesd 2>&1 | grep -E "SUMMARY|Error"
fi
log "ALL DONE"
rm -f logs/isaac_pipeline.lock
