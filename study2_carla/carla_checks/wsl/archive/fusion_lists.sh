#!/usr/bin/env bash
docker exec nodeplace bash -c 'D=/opt/autoware/autoware_launch/share/autoware_launch/config/perception/object_recognition/detection/image_projection_based_fusion; grep -n -E "\[[^]]*,[^]]*,[^]]*,[^]]*,[^]]*\]" $D/*.yaml'
