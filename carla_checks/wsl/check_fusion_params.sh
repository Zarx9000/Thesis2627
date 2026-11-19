#!/usr/bin/env bash
docker exec -u aw nodeplace bash -c 'source /opt/autoware/setup.bash; export ROS_DOMAIN_ID=44
N=/perception/object_recognition/detection/clustering/camera_lidar_fusion/roi_cluster_fusion
for p in iou_threshold.CAR iou_threshold.PEDESTRIAN iou_threshold.UNKNOWN roi_scale_factor trust_distance only_allow_inside_cluster unknown_iou_threshold use_cluster_semantic_type strict_iou_fusion fusion_distance remove_unknown use_iou use_iou_x use_iou_y use_giou; do echo -n "$p: "; ros2 param get $N $p 2>&1 | tail -1; done
cat /opt/autoware/autoware_launch/share/autoware_launch/config/perception/object_recognition/detection/image_projection_based_fusion/roi_cluster_fusion.param.yaml'
