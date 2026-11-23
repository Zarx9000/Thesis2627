# Autoware 0.52.0 (ROS 2 Jazzy, CUDA + TensorRT, autoware_universe prebuilt in /opt/autoware,
# including autoware_carla_interface) + the CARLA 0.9.16 Python client and a few tools.
#
# The base image is pinned by digest: the tag `universe-devel-cuda-jazzy` moves with every
# Autoware release, and this project was built and tested against this exact image
# (created 2026-10-16, Autoware 0.52.0, Python 3.12.3). ~28 GB on disk.
FROM ghcr.io/autowarefoundation/autoware@sha256:fbab26ebb81a15712e2cca03d5694944e49b170e9a86d5474783c493658ab001

# carla==0.9.16: client must match the server version exactly (cp312 wheel).
# networkx + shapely: CARLA's GlobalRoutePlanner (tools/offline/make_routes.py).
# pytest: tests/. ffmpeg (already in the base image): demo video encoding.
RUN pip3 install --no-cache-dir --break-system-packages \
      carla==0.9.16 huggingface_hub networkx shapely pytest \
 && apt-get update \
 && apt-get install -y --no-install-recommends ros-jazzy-rosbag2-storage-mcap \
 && rm -rf /var/lib/apt/lists/*
