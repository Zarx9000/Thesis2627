#!/usr/bin/env bash
cd /mnt/d/Uni/Node_Placement_Study/carla_autoware
scripts/container.sh exec 'timeout 25 ros2 topic hz /perception/object_recognition/detection/rois0 2>&1 | tail -2; timeout 8 ros2 topic echo --once /perception/object_recognition/detection/rois1 2>&1 | head -30 | grep -E "frame_id|x_offset|height|label" | head -8; ros2 node list 2>/dev/null | grep -i -E "roi_cluster|roi_detected|fusion" | head -5; tail -3 results/raw/t3_pilot_C90emu_A_s0/node_roi_emulator.log'
