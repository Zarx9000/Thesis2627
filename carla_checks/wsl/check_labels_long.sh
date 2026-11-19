#!/usr/bin/env bash
docker exec -u aw nodeplace bash -c 'source /opt/autoware/setup.bash; export ROS_DOMAIN_ID=44
(timeout 45 ros2 topic echo /perception/object_recognition/detection/clustering/camera_lidar_fusion/objects 2>/dev/null | grep "label:" | sort | uniq -c | sed "s/^/fused /") &
for i in 0 1 2 3 4 5 6; do (timeout 45 ros2 topic echo /perception/object_recognition/detection/rois$i 2>/dev/null | grep -c x_offset | sed "s/^/rois$i boxes /") & done; wait'
grep "stats t=" /mnt/d/Uni/Node_Placement_Study/carla_autoware/results/raw/t3_pilot_C90emu_A_s0_n1/node_roi_emulator.log | tail -1 | grep -o "stats.*"
