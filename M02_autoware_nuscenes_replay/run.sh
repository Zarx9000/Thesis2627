#!/usr/bin/env bash
# Open a shell in the Autoware container. Run from WSL (Ubuntu):
#   cd /mnt/d/Uni/Thesis/M02_autoware_nuscenes_replay && ./run.sh
# Optional: ./run.sh <command...>  runs a command instead of an interactive shell.
# A second terminal into the same running container:  ./run.sh --attach
set -e
cd "$(dirname "$0")"
export HOST_UID=$(id -u) HOST_GID=$(id -g)
if [ "$1" = "--attach" ]; then
  id=$(docker ps -q --filter ancestor=nusc-perception-sim:jazzy-cuda | head -1)
  [ -z "$id" ] && { echo "no running container; start one with ./run.sh first"; exit 1; }
  exec docker exec -it -u aw "$id" bash -c 'source /opt/autoware/setup.bash; [ -f ros2_ws/install/setup.bash ] && source ros2_ws/install/setup.bash; exec bash'
fi
xhost +local:docker >/dev/null 2>&1 || true
if [ $# -gt 0 ]; then
  exec docker compose -f docker/compose.yaml run --rm --service-ports autoware bash -lc \
    "source /opt/autoware/setup.bash; [ -f ros2_ws/install/setup.bash ] && source ros2_ws/install/setup.bash; $*"
fi
exec docker compose -f docker/compose.yaml run --rm --service-ports autoware bash -c \
  'source /opt/autoware/setup.bash; [ -f ros2_ws/install/setup.bash ] && source ros2_ws/install/setup.bash; exec bash'
