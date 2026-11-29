#!/bin/bash
# Warp prior (warp_latents.npy) for every processed mission that does not have one yet.
cd "$(dirname "$0")/../.."
for d in datasets/chase_v0/*/; do
  [ -f "$d/features/inputs_u8.npy" ] || continue
  [ -f "$d/features/warp_latents.npy" ] && continue
  echo "$(date '+%T') $d"
  .venv/bin/python scripts/precompute_warp.py --dataset "$d" 2>&1 | grep -E "^wrote|Error"
done
echo "$(date '+%T') all done"
