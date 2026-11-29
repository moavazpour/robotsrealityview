#!/bin/bash
# Final evaluation pipeline, runs unattended on the server after training.
#   1. wait for run C2 to finish
#   2. inference-setting sweep on a 300-frame clip of one val mission -> pick lowest LPIPS
#   3. full evaluation of both val missions with that setting + demo videos (C2 best.pt)
#   4. baselines on the same missions: run C (no warp, step 10k) and the warp prior alone
#   5. TAESD decoder quality (same setting, no video) and end-to-end latency (SD-VAE vs TAESD)
# Results: outputs/eval/*, outputs/latency_*.json, logs/final_pipeline.log
cd "$(dirname "$0")/../.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python
C2=runs/multi_c2_warp/checkpoints/best.pt
C=runs/multi_c_s/checkpoints/best.pt
VAL="2024-11-04-10-57-34 2024-11-25-14-57-08"
SWEEP=logs/final_sweep.jsonl
log() { echo "$(date '+%F %T') $*"; }

log "waiting for run C2"
until grep -qE "^done:" logs/train_multi_c2_warp_resume2.log 2>/dev/null; do
  grep -q Traceback logs/train_multi_c2_warp_resume2.log 2>/dev/null && { log "C2 crashed"; exit 1; }
  sleep 60
done
log "C2 finished; best.pt step $($PY -c "import torch;print(torch.load('$C2',map_location='cpu')['step'])" 2>/dev/null)"

log "2. inference sweep"
: > $SWEEP
for cfg in "prev 0.5 3" "prev 0.7 6" "warp 0.5 3" "warp 0.5 6" "warp 0.7 6"; do
  set -- $cfg
  $PY scripts/evaluate.py --ckpt $C2 --val 2024-11-25-14-57-08 --max-frames 300 --video-seconds 0 \
      --frame-init $1 --s-warm $2 --warm-steps $3 --cold-from-warp 0.5 --tag "sweep/$1_s$2_k$3" 2>/dev/null \
      | grep '^{"psnr' >> $SWEEP
  log "  $cfg: $(tail -1 $SWEEP | cut -c1-80)"
done
read FI SW WS < <($PY -c "
import json
rs=[json.loads(l) for l in open('$SWEEP')]
b=min(rs,key=lambda r:r['lpips'])
print(b['frame_init'],b['s_warm'],b['warm_steps'])")
log "best setting: frame-init $FI s-warm $SW warm-steps $WS"

log "3. full evaluation C2 (+ demo videos)"
$PY scripts/evaluate.py --ckpt $C2 --val $VAL --video-seconds 180 --frame-init $FI --s-warm $SW \
    --warm-steps $WS --cold-from-warp 0.5 --tag final 2>&1 | grep -E '^\{"psnr|wrote|Error'

log "4a. baseline C (no warp), default settings"
$PY scripts/evaluate.py --ckpt $C --val $VAL --video-seconds 60 --tag baseline 2>&1 | grep -E '^\{"psnr|wrote|Error'
log "4b. warp prior alone (all frames)"
$PY scripts/eval_warp_baseline.py --val $VAL --n 100000 2>&1 | grep -E '^20|wrote|Error'

log "5a. TAESD decoder quality"
$PY scripts/evaluate.py --ckpt $C2 --val $VAL --video-seconds 0 --frame-init $FI --s-warm $SW \
    --warm-steps $WS --cold-from-warp 0.5 --decoder taesd --tag final_taesd 2>&1 | grep -E '^\{"psnr|wrote|Error'
log "5b. latency"
$PY scripts/bench_latency.py --ckpt $C2 --decoder vae 2>&1 | grep -E "^warm|^cold|wrote"
$PY scripts/bench_latency.py --ckpt $C2 --decoder taesd 2>&1 | grep -E "^warm|^cold|wrote"
log "ALL DONE"
