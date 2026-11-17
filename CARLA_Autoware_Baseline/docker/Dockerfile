# Autoware 0.52 (ROS 2 Jazzy, CUDA + TensorRT, autoware_universe prebuilt in /opt/autoware,
# including autoware_carla_interface) plus the CARLA 0.9.16 Python client (cp312 wheel).
FROM ghcr.io/autowarefoundation/autoware:universe-devel-cuda-jazzy

RUN pip3 install --no-cache-dir --break-system-packages carla==0.9.16 huggingface_hub networkx shapely \
 && apt-get update \
 && apt-get install -y --no-install-recommends ros-jazzy-rosbag2-storage-mcap \
 && rm -rf /var/lib/apt/lists/*
