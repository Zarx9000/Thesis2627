#!/usr/bin/env bash
# rebuild.sh -- stop any running stack, rebuild the ROS 2 workspace (bridge) and run the unit tests in the container.
# Run from WSL (Ubuntu) after editing carla_autoware/ros2_ws/.
cd "$(dirname "$0")/../../carla_autoware" || exit 1
scripts/container.sh exec 'bash tools/stop_stack.sh >/dev/null 2>&1; pgrep -fa "ros2|run_scenario|node_roi" | head -3'
scripts/container.sh ws 2>&1 | tail -2
scripts/container.sh test 2>&1 | tail -1
