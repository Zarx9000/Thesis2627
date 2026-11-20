#!/usr/bin/env bash
docker exec -u aw nodeplace bash -c 'source /opt/autoware/setup.bash; export ROS_DOMAIN_ID=44
ros2 topic list | grep -i -E "fusion|rois|clustering" | head -20
for t in $(ros2 topic list | grep -E "camera_lidar_fusion/objects$|roi_cluster_fusion.*objects$|clustering/camera_lidar_fusion/clusters$" | head -3); do echo "== $t"; timeout 20 ros2 topic hz $t 2>&1 | tail -2; done
echo "== fused objects with labels (one message):"; T=$(ros2 topic list | grep -E "detection/clustering/camera_lidar_fusion/objects$" | head -1); [ -n "$T" ] && timeout 15 ros2 topic echo --once $T 2>/dev/null | grep -E "label:|probability" | sort | uniq -c | head'
