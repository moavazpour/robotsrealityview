#!/bin/bash
# Start (or resume) the Isaac dataset generator as a detached container that docker restarts by itself
# after a reboot / crash (--restart unless-stopped). Finished episodes are kept; the episode in progress
# is redone. When its share is done the container just idles; the last one to finish writes ALL_DONE.
#
#   one generator           : bash isaac/run_generator.sh
#   two in parallel (faster): bash isaac/run_generator.sh 0 2 ; bash isaac/run_generator.sh 1 2 12g
#                             args: shard index, number of shards, optional RAM cap for that container
#   pause                   : docker stop rrv_isaacgen rrv_isaacgen1   (resume later with the same commands)
#   progress                : .venv/bin/python scripts/pipeline_status.py
I=${1:-0}; N=${2:-1}; MEM=${3:-}
OUT=/dataset/isaac_rv_v1
NAME=rrv_isaacgen; [ "$I" != 0 ] && NAME=rrv_isaacgen$I
LIM=""; [ -n "$MEM" ] && LIM="--memory=$MEM --memory-swap=$MEM"
D=~/docker/isaac-sim; R=~/RobotsRealityView
docker rm -f $NAME >/dev/null 2>&1
docker run -d --name $NAME --restart unless-stopped --gpus all --network=host --entrypoint bash $LIM \
  -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
  -v $D/cache/main:/isaac-sim/.cache:rw -v $D/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \
  -v $D/logs:/isaac-sim/.nvidia-omniverse/logs:rw -v $D/data:/isaac-sim/.local/share/ov/data:rw \
  -v $D/pkg:/isaac-sim/.local/share/ov/pkg:rw -v $R:/rrv:rw -v $HOME/dataset:/dataset:rw -u 1234:1234 \
  nvcr.io/nvidia/isaac-sim:6.2.0 -c "
    umask 000
    until [ -f $OUT/ALL_DONE ] || [ -f $OUT/SHARD_${I}of${N}_DONE ]; do
      /isaac-sim/python.sh /rrv/isaac/rv_gen.py --out $OUT --shard $I/$N >> /rrv/logs/isaacgen${I}_stdout.log 2>&1
      sleep 10
    done
    sleep infinity"
echo "started $NAME (shard $I/$N ${MEM:+, RAM cap $MEM}): $OUT/generator.log"
