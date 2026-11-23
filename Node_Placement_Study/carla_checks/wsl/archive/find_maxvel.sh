#!/usr/bin/env bash
cd /mnt/d/Uni/Node_Placement_Study/carla_autoware
scripts/container.sh exec 'f=$(find /opt/autoware -name common.param.yaml -path "*autoware_launch*" 2>/dev/null | head -3); echo "$f"; for x in $f; do grep -n "max_vel" $x; done; grep -rn "common.param.yaml\|common_param_path" $(find /opt/autoware -path "*autoware_launch*" -name "*.launch.xml" 2>/dev/null) 2>/dev/null | head -6'
