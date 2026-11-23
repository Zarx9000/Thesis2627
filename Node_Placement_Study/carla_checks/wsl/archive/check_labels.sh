#!/usr/bin/env bash
docker exec -u aw nodeplace bash -c 'source /opt/autoware/setup.bash; export ROS_DOMAIN_ID=44
echo "== fused labels over 15 s:"; timeout 15 ros2 topic echo /perception/object_recognition/detection/clustering/camera_lidar_fusion/objects 2>/dev/null | grep -E "^\s+- label:|^  - label:|label:" | sort | uniq -c
echo "== emulator rois labels over 8 s (pod 0..2):"; for i in 0 1 2; do timeout 8 ros2 topic echo /perception/object_recognition/detection/rois$i 2>/dev/null | grep -E "label:" | sort | uniq -c; done
echo "== final objects labels 10 s:"; timeout 10 ros2 topic echo /perception/object_recognition/objects 2>/dev/null | grep -E "label:" | sort | uniq -c'
