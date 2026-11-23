#!/usr/bin/env bash
docker exec -u aw nodeplace bash -c "source /opt/autoware/setup.bash; export ROS_DOMAIN_ID=44; timeout 60 python3 /home/aw/carla_checks/tier3_fusion_probe.py --pod ${1:-5} --n 5 2>&1 | tail -30"
