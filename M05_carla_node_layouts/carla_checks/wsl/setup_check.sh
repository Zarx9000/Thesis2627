#!/usr/bin/env bash
# setup_check.sh -- build the workspace, run its unit tests and check mounts / imports inside the nodeplace container.
# Run from WSL (Ubuntu) after a fresh clone or after moving the repository (needs: scripts/container.sh up).
set -e
cd "$(dirname "$0")/../../carla_autoware"
scripts/container.sh ws 2>&1 | tail -4
scripts/container.sh test 2>&1 | tail -6
scripts/container.sh exec 'ls /home/aw/placement/layouts; ls /home/aw/carla_checks | head -5; python3 -c "import tier4_perception_msgs.msg, tf2_ros, carla, yaml; print(\"imports ok\")"'
