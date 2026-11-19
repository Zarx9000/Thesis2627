#!/usr/bin/env bash
# Samples camera_lidar_fusion labels (20 s every 2 min) of the active Tier 3 run while the night queue holds its lock.
OUT=/mnt/d/Uni/Node_Placement_Study/carla_checks/runs/night_fusion_labels.tsv
LOCK=/mnt/d/Uni/Node_Placement_Study/carla_checks/runs/night_pilot.lock
RAW=/mnt/d/Uni/Node_Placement_Study/carla_autoware/results/raw
echo -e "time\trun\tlabel0_unknown\tlabel1_car\tlabel2_truck\tlabel7_pedestrian\tother" > $OUT
while [ -d $LOCK ]; do
  RUN=$(ls -td $RAW/t3_pilot_*_n1 2>/dev/null | head -1 | xargs -r basename)
  if [ -n "$RUN" ] && [ ! -f $RAW/$RUN/summary.json ] && [ -f $RAW/$RUN/autoware.log ]; then
    L=$(docker exec -u aw nodeplace bash -c 'source /opt/autoware/setup.bash; export ROS_DOMAIN_ID=44; timeout 20 ros2 topic echo /perception/object_recognition/detection/clustering/camera_lidar_fusion/objects 2>/dev/null | grep -o "label: [0-9]*"' 2>/dev/null)
    c() { echo "$L" | grep -c "label: $1\$"; }
    o=$(echo "$L" | grep -v -c -E "label: (0|1|2|7)$")
    echo -e "$(date +%H:%M:%S)\t$RUN\t$(c 0)\t$(c 1)\t$(c 2)\t$(c 7)\t$o" >> $OUT
  fi
  sleep 100
done
