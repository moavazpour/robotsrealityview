#!/usr/bin/env bash
# Detailed evaluation of isaac_c5 after training: checkpoint sweep -> evaluation on held-out val episodes ->
# latency on an otherwise idle GPU -> report. Waits for the trainer first; starts no further training.
set -u
cd ~/RobotsRealityView
PY=.venv/bin/python
LOG=logs/deep_eval.log
OUT=outputs/deep_eval/isaac_c5
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
while pgrep -f "[t]rain_multi.py --name isaac_c5" > /dev/null; do sleep 60; done
log "trainer finished; checkpoint sweep"
$PY scripts/isaac_deep_eval.py --run isaac_c5 --sweep >> $LOG 2>&1 || { log "sweep FAILED"; exit 1; }
log "main evaluation"
$PY scripts/isaac_deep_eval.py --run isaac_c5 --n-seen ${N_SEEN:-0} --n-unseen ${N_UNSEEN:-23} --videos 3 >> $LOG 2>&1 \
  || { log "evaluation FAILED"; exit 1; }
$PY scripts/deep_eval_report.py --dir $OUT > /dev/null 2>> $LOG
log "main evaluation done; latency once the GPU is idle"
while pgrep -f "[i]saac_eval.py" > /dev/null; do sleep 30; done
mkdir -p ${OUT}_latency && cp $OUT/sweep.json ${OUT}_latency/
$PY scripts/isaac_deep_eval.py --run isaac_c5 --tag isaac_c5_latency --n-seen 1 --n-unseen 1 --frames 90 --videos 0 \
  --latency >> $LOG 2>&1 && cp ${OUT}_latency/latency.json $OUT/
$PY scripts/deep_eval_report.py --dir $OUT > /dev/null 2>> $LOG
log "DEEP EVAL DONE"
