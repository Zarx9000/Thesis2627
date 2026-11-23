#!/usr/bin/env bash
docker exec -u aw nodeplace bash -c 'source /opt/autoware/setup.bash; export ROS_DOMAIN_ID=44
for i in 0 1 2 3 4 5 6; do n=$(timeout 6 ros2 topic echo /perception/object_recognition/detection/rois$i 2>/dev/null | grep -c "x_offset"); echo "rois$i roi boxes in 6 s: $n"; done
timeout 6 ros2 topic echo --once /perception/object_recognition/detection/rois0 2>/dev/null | head -30'
tail -3 /mnt/d/Uni/Node_Placement_Study/carla_autoware/results/raw/t3_pilot_C90emu_A_s0/node_roi_emulator.log | cut -c1-250
