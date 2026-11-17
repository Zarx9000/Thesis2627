#!/usr/bin/env bash
# Open a shell in the Autoware container. Run from WSL (Ubuntu):
#   cd /mnt/d/Uni/Thesis/CARLA_Autoware_Baseline && ./run.sh
# ./run.sh <command...>  runs a command instead of an interactive shell.
# ./run.sh --attach      opens a second shell in the running container.
set -e
cd "$(dirname "$0")"
export HOST_UID=$(id -u) HOST_GID=$(id -g)
SRC='source /opt/autoware/setup.bash; [ -f ros2_ws/install/setup.bash ] && source ros2_ws/install/setup.bash'
if [ "$1" = "--attach" ]; then
  id=$(docker ps -q --filter ancestor=carla-autoware-baseline:jazzy-cuda | head -1)
  [ -z "$id" ] && { echo "no running container; start one with ./run.sh first"; exit 1; }
  exec docker exec -it -u aw "$id" bash -c "$SRC; exec bash"
fi
xhost +local:docker >/dev/null 2>&1 || true
if [ $# -gt 0 ]; then
  exec docker compose -f docker/compose.yaml run --rm autoware bash -lc "$SRC; $*"
fi
exec docker compose -f docker/compose.yaml run --rm autoware bash -c "$SRC; exec bash"
