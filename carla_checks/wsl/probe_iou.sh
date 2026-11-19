#!/usr/bin/env bash
docker exec -u aw nodeplace bash -c 'source /opt/autoware/setup.bash; export ROS_DOMAIN_ID=44
N=/perception/object_recognition/detection/clustering/camera_lidar_fusion/roi_cluster_fusion
ros2 param set $N iou_threshold.CAR 0.1 2>&1 | tail -1
(timeout 40 ros2 topic echo /perception/object_recognition/detection/clustering/camera_lidar_fusion/objects 2>/dev/null | grep "label:" | sort | uniq -c | sed "s/^/fused /") &
(timeout 40 ros2 topic echo /perception/object_recognition/detection/rois5 2>/dev/null | grep -c x_offset | sed "s/^/rois5 boxes /") &
wait
ros2 param set $N iou_threshold.CAR 0.65 2>&1 | tail -1'
