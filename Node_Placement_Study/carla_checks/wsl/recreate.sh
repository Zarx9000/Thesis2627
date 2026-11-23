#!/usr/bin/env bash
# recreate.sh -- (re)create the nodeplace container and confirm the speed-cap overlay and the built workspace.
# Run from WSL (Ubuntu); called by queue_supervisor.ps1 when the container is missing.
cd "$(dirname "$0")/../../carla_autoware" || exit 1
scripts/container.sh up
scripts/container.sh exec 'grep -n "max_vel:" /opt/autoware/autoware_launch/share/autoware_launch/config/planning/scenario_planning/common/common.param.yaml; test -f ros2_ws/install/setup.bash && echo workspace ok'
