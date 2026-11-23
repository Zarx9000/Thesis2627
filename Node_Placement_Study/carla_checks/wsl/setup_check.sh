#!/usr/bin/env bash
# Build the copied workspace, run its unit tests and check mounts / imports inside the nodeplace container.
set -e
cd /mnt/d/Uni/Node_Placement_Study/carla_autoware
scripts/container.sh ws 2>&1 | tail -4
scripts/container.sh test 2>&1 | tail -6
scripts/container.sh exec 'ls /home/aw/placement/layouts; ls /home/aw/carla_checks | head -5; python3 -c "import tier4_perception_msgs.msg, tf2_ros, carla, yaml; print(\"imports ok\")"'
