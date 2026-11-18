#!/usr/bin/env bash
cd /mnt/d/Uni/Node_Placement_Study/carla_autoware
scripts/container.sh up
scripts/container.sh exec 'grep -n "max_vel:" /opt/autoware/autoware_launch/share/autoware_launch/config/planning/scenario_planning/common/common.param.yaml; test -f ros2_ws/install/setup.bash && echo workspace ok'
