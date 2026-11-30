#!/bin/bash
# Start (or resume) the Isaac dataset generator as a detached container that docker restarts by itself
# after a reboot / crash (--restart unless-stopped). Finished episodes are kept; the episode in progress
# is redone. When everything is done the container just idles (writes ALL_DONE).
#   start / resume : bash isaac/run_generator.sh
#   pause          : docker stop rrv_isaacgen        (resume later with this script again)
#   progress       : .venv/bin/python isaac/gen_status.py
OUT=${1:-/dataset/isaac_rv_v1}
D=~/docker/isaac-sim; R=~/RobotsRealityView
docker rm -f rrv_isaacgen >/dev/null 2>&1
docker run -d --name rrv_isaacgen --restart unless-stopped --gpus all --network=host --entrypoint bash \
  -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
  -v $D/cache/main:/isaac-sim/.cache:rw -v $D/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \
  -v $D/logs:/isaac-sim/.nvidia-omniverse/logs:rw -v $D/data:/isaac-sim/.local/share/ov/data:rw \
  -v $D/pkg:/isaac-sim/.local/share/ov/pkg:rw -v $R:/rrv:rw -v $HOME/dataset:/dataset:rw -u 1234:1234 \
  nvcr.io/nvidia/isaac-sim:6.2.0 -c "
    umask 000
    until [ -f $OUT/ALL_DONE ]; do
      /isaac-sim/python.sh /rrv/isaac/rv_gen.py --out $OUT >> /rrv/logs/isaacgen_stdout.log 2>&1
      sleep 10
    done
    sleep infinity"
echo "started: docker logs / $OUT/generator.log"
