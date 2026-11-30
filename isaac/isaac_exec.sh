# usage: isaac_exec.sh <script relative to ~/RobotsRealityView> [args]
D=~/docker/isaac-sim; R=~/RobotsRealityView
docker run --rm --gpus all --network=host --entrypoint bash -e ACCEPT_EULA=Y -e PRIVACY_CONSENT=Y \
  -v $D/cache/main:/isaac-sim/.cache:rw -v $D/cache/computecache:/isaac-sim/.nv/ComputeCache:rw \
  -v $D/logs:/isaac-sim/.nvidia-omniverse/logs:rw -v $D/data:/isaac-sim/.local/share/ov/data:rw \
  -v $D/pkg:/isaac-sim/.local/share/ov/pkg:rw -v $R:/rrv:rw -v $HOME/dataset:/dataset:rw -u 1234:1234 \
  nvcr.io/nvidia/isaac-sim:6.2.0 -c "umask 000; /isaac-sim/python.sh /rrv/$*"
