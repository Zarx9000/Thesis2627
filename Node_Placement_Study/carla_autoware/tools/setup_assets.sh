#!/usr/bin/env bash
# Download and verify everything that is not in git. Runs inside the container
# (scripts/container.sh assets). Safe to re-run: verified files are skipped.
#
#   maps/Town01/pointcloud_map.pcd      190 MB  CARLA autoware-contents (y-inverted Town01)
#   data/ml_models/lidar_centerpoint/    40 MB  CenterPoint v3.0 (Hugging Face, AutowareFoundation)
#   data/ml_models/tensorrt_yolox/       60 MB  YOLOX-s+ with 16-class segmentation (Autoware artifacts)
#
# The Lanelet2 map (with our 36 traffic lights added) is in git already.
# SHA-256 values are those of the files this project was developed with (2026-11-17).
set -euo pipefail
cd "$(dirname "$0")/.."
fail=0

get() {  # get <url> <dest> <sha256>
  local url=$1 dest=$2 sha=$3
  mkdir -p "$(dirname "$dest")"
  if [ -f "$dest" ] && echo "$sha  $dest" | sha256sum -c --status; then
    echo "ok        $dest"; return
  fi
  echo "download  $dest"
  curl -fL --retry 3 -s -o "$dest.part" "$url"
  if echo "$sha  $dest.part" | sha256sum -c --status; then
    mv "$dest.part" "$dest"; echo "verified  $dest"
  else
    echo "CHECKSUM MISMATCH for $dest (upstream file changed?). Kept as $dest.part"; fail=1
  fi
}

MAPS=https://bitbucket.org/carla-simulator/autoware-contents/raw/master/maps
get $MAPS/point_cloud_maps/Town01.pcd maps/Town01/pointcloud_map.pcd \
  296d6429ae0190b19a35458a155d76d8e3c4f460eb718cde3d669bc5a8f03ba2

HF=https://huggingface.co/AutowareFoundation/lidar_centerpoint/resolve/v3.0
CP=data/ml_models/lidar_centerpoint
get $HF/pts_voxel_encoder_centerpoint.onnx $CP/pts_voxel_encoder_centerpoint.onnx \
  dc1a876580d86ee7a341d543f8ade2ede7f43bd032dc5b44155b1f0175405764
get $HF/pts_backbone_neck_head_centerpoint.onnx $CP/pts_backbone_neck_head_centerpoint.onnx \
  3fe7e128955646740c41a25be0c8f141d5a94594fe79d7405fe2a859e391542e
get $HF/centerpoint_ml_package.param.yaml $CP/centerpoint_ml_package.param.yaml \
  9bbc16e521dd87c91cbadf1cb89c8b81393d1f8e1069af385aaba677576f0e27
get $HF/detection_class_remapper.param.yaml $CP/detection_class_remapper.param.yaml \
  c711f8875ece9b527dfe31ffc75f8c0de2e77945ef67860a959a4e04c36772d5
get $HF/deploy_metadata.yaml $CP/deploy_metadata.yaml \
  1d1784b58f515c7e1ba193a532d4bd102c112a96b8f1cc937dbdfd8b68585605

AW=https://awf.ml.dev.web.auto/perception/models
YX=data/ml_models/tensorrt_yolox
YM=yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls
get $AW/object_detection_semseg_yolox_s/v1/$YM.onnx $YX/$YM.onnx \
  73b3812432cedf65cebf02ca4cb630542fc3b1671c4c0fbf7cee50fa38e416a8
get $AW/object_detection_semseg_yolox_s/v1/$YM.EntropyV2-calibration.table $YX/$YM.EntropyV2-calibration.table \
  28cd6524d4bcdb2809592a225d28330433e58dc02c92169ea555b44c1a51a584
get $AW/object_detection_semseg_yolox_s/v1/semseg_color_map.csv $YX/semseg_color_map.csv \
  3d93ca05f31b63424d7d7246a01a2365953705a0ed3323ba5b6fddd744a4bfea
get $AW/label.txt $YX/label.txt \
  3540a365bfd6d8afb1b5d8df4ec47f82cb984760d3270c9b41dbbb3422d09a0c

if [ $fail = 0 ]; then echo "all assets present and verified"; else echo "some assets failed verification"; exit 1; fi
