#!/usr/bin/env bash
cd /mnt/d/Uni/Node_Placement_Study/carla_autoware
scripts/container.sh exec 'bash tools/stop_stack.sh >/dev/null 2>&1; pgrep -fa "ros2|run_scenario|node_roi" | head -3'
scripts/container.sh ws 2>&1 | tail -2
scripts/container.sh test 2>&1 | tail -1
