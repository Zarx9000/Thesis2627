#!/usr/bin/env bash
# Manage the Autoware container. Run from WSL (Ubuntu), from any directory.
#
# Usage: scripts/container.sh <command> [args]
#   build      build the Docker image (first time pulls the ~28 GB Autoware base image)
#   up         start the long-running container in the background (replaces an old one)
#   assets     download and verify maps + ML models (~300 MB) into maps/ and data/
#   ws         build the ROS 2 workspace (ros2_ws) inside the container
#   engines    build the YOLOX TensorRT engine once (~8 min on an RTX 3060 Laptop; stop CARLA first)
#   test       run the unit tests (tests/)
#   shell      interactive shell in the container (Autoware + workspace sourced)
#   exec CMD   run CMD in the container, from the project root, workspace sourced
#   status     container, GPU and CARLA reachability at a glance
#   down       stop and remove the container
#
# Settings come from ../.env (or ../.env.example when .env does not exist).
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
ENV_FILE="$ROOT/.env"
[ -f "$ENV_FILE" ] || ENV_FILE="$ROOT/.env.example"
set -a; source <(tr -d '\r' < "$ENV_FILE" | grep -E '^[A-Z_]+='); set +a
export HOST_UID=$(id -u) HOST_GID=$(id -g)
COMPOSE=(docker compose --env-file "$ENV_FILE" -f "$ROOT/docker/compose.yaml")
SRC='source /opt/autoware/setup.bash; if [ -f /home/aw/baseline/ros2_ws/install/setup.bash ]; then source /home/aw/baseline/ros2_ws/install/setup.bash; fi'

running() { [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" = "true" ]; }
need_running() { running || { echo "container '$CONTAINER_NAME' is not running: scripts/container.sh up"; exit 1; }; }
in_container() { need_running; docker exec -u aw "$CONTAINER_NAME" bash -c "$SRC; cd /home/aw/baseline; $*"; }

cmd=${1:-help}; shift || true
case "$cmd" in
  build)   "${COMPOSE[@]}" build ;;
  up)
    docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
    mkdir -p "$ROOT/data/ml_models" "$ROOT/results"
    "${COMPOSE[@]}" run -d --name "$CONTAINER_NAME" autoware sleep infinity >/dev/null
    for _ in $(seq 1 30); do running && break; sleep 1; done
    echo "container '$CONTAINER_NAME' is up" ;;
  assets)  in_container "bash tools/setup_assets.sh" ;;
  ws)      in_container "cd ros2_ws && colcon build --symlink-install" ;;
  engines) in_container "ros2 launch nusc_carla_bridge camera_detector.launch.py cameras:=0 build_only:=true" ;;
  test)    in_container "python3 -m pytest -q tests" ;;
  shell)   need_running; docker exec -it -u aw "$CONTAINER_NAME" bash -c "$SRC; cd /home/aw/baseline; exec bash" ;;
  exec)    in_container "$*" ;;
  status)
    echo -n "container '$CONTAINER_NAME': "; running && echo running || echo "not running"
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null || echo "nvidia-smi not available in WSL"
    if running; then
      in_container "python3 -c \"import carla; c=carla.Client('host.docker.internal',2000); c.set_timeout(5); print('CARLA', c.get_server_version(), c.get_world().get_map().name)\"" 2>/dev/null \
        || echo "CARLA not reachable (start it on Windows: scripts\\start_carla.ps1)"
      in_container "test -f ros2_ws/install/setup.bash && echo 'workspace built' || echo 'workspace not built: scripts/container.sh ws'"
      in_container "ls data/ml_models/tensorrt_yolox/*.engine >/dev/null 2>&1 && echo 'YOLOX engine present' || echo 'YOLOX engine missing: scripts/container.sh engines'"
    fi ;;
  down)    docker rm -f "$CONTAINER_NAME" >/dev/null && echo "container '$CONTAINER_NAME' removed" ;;
  *)       sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; [ "$cmd" = help ] ;;
esac
