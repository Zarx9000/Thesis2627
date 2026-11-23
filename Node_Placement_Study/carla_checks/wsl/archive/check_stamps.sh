#!/usr/bin/env bash
docker exec -u aw nodeplace bash -c 'source /opt/autoware/setup.bash; export ROS_DOMAIN_ID=44
(timeout 6 ros2 topic echo /perception/object_recognition/detection/clustering/clusters --field header.stamp 2>/dev/null | grep -E "sec" | paste - - | head -8 | sed "s/^/clusters /") &
(timeout 6 ros2 topic echo /perception/object_recognition/detection/rois5 --field header.stamp 2>/dev/null | grep -E "sec" | paste - - | head -8 | sed "s/^/rois5 /") &
(timeout 6 ros2 topic echo /sensing/lidar/concatenated/pointcloud --field header.stamp 2>/dev/null | grep -E "sec" | paste - - | head -4 | sed "s/^/lidar /") &
wait
ros2 topic info -v /perception/object_recognition/detection/rois5 | grep -E "Reliability|Durability|Node name" | head -8
ros2 param get /perception/object_recognition/detection/clustering/camera_lidar_fusion/roi_cluster_fusion rois_timestamp_offsets
ros2 param get /perception/object_recognition/detection/clustering/camera_lidar_fusion/roi_cluster_fusion input_rois_number 2>/dev/null; ros2 param list /perception/object_recognition/detection/clustering/camera_lidar_fusion/roi_cluster_fusion | grep -i -E "iou|roi|rois" | head -20'
