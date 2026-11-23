#!/usr/bin/env bash
docker exec -u aw nodeplace bash -c '
FC=/opt/autoware/autoware_launch/share/autoware_launch/config/perception/object_recognition/detection/image_projection_based_fusion/fusion_common.param.yaml
S=/home/aw/baseline/docker/overlay/fusion_common.param.yaml.stock
python3 /home/aw/baseline/tools/make_fusion_params.py $S $FC emu 7 && grep offsets $FC
python3 /home/aw/baseline/tools/make_fusion_params.py $S $FC stock && grep offsets $FC && cmp $S $FC && echo stock-identical'
