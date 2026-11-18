#!/usr/bin/env bash
cd /mnt/d/Uni/Node_Placement_Study/carla_autoware
scripts/container.sh exec 'A=$(ros2 pkg prefix autoware_launch)/share/autoware_launch; grep -rn -E "image_number|camera_info0" $A/launch | head; grep -n "perception_mode\|image_number" $A/launch/components/tier4_perception_component.launch.xml | head'
