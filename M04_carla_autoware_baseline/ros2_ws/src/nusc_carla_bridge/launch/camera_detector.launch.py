"""Autoware YOLOX on the 6 nuScenes cameras, as composable nodes in ONE container.

Autoware 0.52 does not start the 2D detector itself (camera_lidar_detector.launch.xml:
enable_2d_detection defaults to false, "2d detection runs on a separate machine"); the
camera-LiDAR fusion just waits for /perception/object_recognition/detection/rois{i}.
This launch provides those topics:
  /sensing/camera/camera{i}/image_raw -> TrtYoloXNode -> .../detection/rois{i} (+ mask{i})

One container instead of 6 processes: they share a single CUDA context. Learned in
an earlier project of this thesis (M02_autoware_nuscenes_replay): 6 separate YOLOX processes needed
~1.8 GB RAM each and swapped the 12 GB WSL VM.

Usage: ros2 launch nusc_carla_bridge camera_detector.launch.py [cameras:=0,1,2,3,4,5]
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import ComposableNodeContainer, SetParameter
from launch_ros.descriptions import ComposableNode

MODEL = "yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls"


def make_container(context):
    cams = [c.strip() for c in context.launch_configurations["cameras"].split(",") if c.strip()]
    data = os.path.expanduser(context.launch_configurations["data_path"])
    share = get_package_share_directory("autoware_tensorrt_yolox")
    params = {
        "model_path": f"{data}/tensorrt_yolox/{MODEL}.onnx",
        "label_path": f"{data}/tensorrt_yolox/label.txt",
        "semantic_segmentation_color_map_path": f"{data}/tensorrt_yolox/semseg_color_map.csv",
        "roi_remap_path": f"{share}/config/roi_label_remap.csv",
        "roi_to_semantic_segmentation_remap_path": f"{share}/config/roi_to_semseg_label_remap.csv",
        "build_only": context.launch_configurations["build_only"] == "true",
    }
    nodes = [ComposableNode(
        package="autoware_tensorrt_yolox",
        plugin="autoware::tensorrt_yolox::TrtYoloXNode",
        name=f"tensorrt_yolox_{i}",
        remappings=[("~/in/image", f"/sensing/camera/camera{i}/image_raw"),
                    ("~/out/objects", f"/perception/object_recognition/detection/rois{i}"),
                    ("~/out/mask", f"/perception/object_recognition/detection/mask{i}")],
        parameters=[f"{share}/config/yolox_s_plus_opt.param.yaml", params]) for i in cams]
    return [ComposableNodeContainer(
        name="camera_detector_container", namespace="", package="rclcpp_components",
        executable="component_container_mt", composable_node_descriptions=nodes, output="screen")]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("cameras", default_value="0,1,2,3,4,5"),
        DeclareLaunchArgument("data_path", default_value="/home/aw/autoware_data/ml_models"),
        DeclareLaunchArgument("build_only", default_value="false"),
        SetParameter(name="use_sim_time", value=True),
        OpaqueFunction(function=make_container),
    ])
