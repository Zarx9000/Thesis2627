#!/usr/bin/env bash
cd /mnt/d/Uni/Node_Placement_Study/carla_autoware
scripts/container.sh exec 'P=$(ros2 pkg prefix tier4_perception_launch)/share/tier4_perception_launch; grep -rn -E "image_number|rois_number|input/rois[0-9]|camera_info[0-9]" $P/launch | head -25; A=$(ros2 pkg prefix autoware_launch)/share/autoware_launch; grep -rn -E "image_number|camera_count" $A/launch | head'
