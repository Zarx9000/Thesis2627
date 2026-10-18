# Autoware (ROS 2 Jazzy, CUDA + TensorRT, all of autoware_universe prebuilt in /opt/autoware)
# plus the two Python libraries our own nodes need that are not in the base image.
FROM ghcr.io/autowarefoundation/autoware:universe-devel-cuda-jazzy

RUN apt-get update \
 && apt-get install -y --no-install-recommends python3-aiohttp ros-jazzy-rosbag2-storage-mcap \
 && rm -rf /var/lib/apt/lists/*
