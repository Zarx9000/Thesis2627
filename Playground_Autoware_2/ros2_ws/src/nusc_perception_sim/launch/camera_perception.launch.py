"""Autoware 2D perception on each camera: JPEG decompression + YOLOX (boxes + semantic mask).

For every selected camera i, two Autoware nodes are loaded:
  ImageTransportDecompressor : /sensing/camera/camera{i}/image_raw/compressed -> .../image_raw
  TrtYoloXNode               : .../image_raw -> /perception/object_recognition/detection/rois{i}
                                             -> /perception/object_recognition/detection/mask{i}

WHY ONE PROCESS ("composable nodes in a container")
  Started as 12 separate processes, each YOLOX needed ~1.8 GB RAM (its own CUDA context
  and TensorRT runtime) and the decompressed 4.3 MB images were serialised and copied
  through DDS between processes: 6 cameras overloaded a 12 GB laptop. Loaded as
  components into one container they share a single CUDA context, and with
  use_intra_process_comms the raw image is handed over as a pointer, not copied.
  This is also how Autoware itself deploys perception on the car.

Usage: ros2 launch nusc_perception_sim camera_perception.launch.py cameras:=0,1,2
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch_ros.actions import ComposableNodeContainer, SetParameter
from launch_ros.descriptions import ComposableNode

MODEL = 'yolox-sPlus-opt-pseudoV2-T4-960x960-T4-seg16cls'


def make_container(context):
    cams = [c.strip() for c in context.launch_configurations['cameras'].split(',') if c.strip()]
    data = os.path.expanduser(context.launch_configurations['data_path'])
    yolox_share = get_package_share_directory('autoware_tensorrt_yolox')
    dec_share = get_package_share_directory('autoware_image_transport_decompressor')
    yolox_params = {
        'model_path': f'{data}/tensorrt_yolox/{MODEL}.onnx',
        'label_path': f'{data}/tensorrt_yolox/label.txt',
        'semantic_segmentation_color_map_path': f'{data}/tensorrt_yolox/semseg_color_map.csv',
        'roi_remap_path': f'{yolox_share}/config/roi_label_remap.csv',
        'roi_to_semantic_segmentation_remap_path': f'{yolox_share}/config/roi_to_semseg_label_remap.csv',
        'build_only': False,
    }
    intra = [{'use_intra_process_comms': True}]
    nodes = []
    for i in cams:
        raw = f'/sensing/camera/camera{i}/image_raw'
        nodes.append(ComposableNode(
            package='autoware_image_transport_decompressor',
            plugin='autoware::image_preprocessor::ImageTransportDecompressor',
            name=f'image_transport_decompressor_{i}',
            remappings=[('~/input/compressed_image', raw + '/compressed'), ('~/output/raw_image', raw)],
            parameters=[f'{dec_share}/config/image_transport_decompressor.param.yaml'],
            extra_arguments=intra))
        nodes.append(ComposableNode(
            package='autoware_tensorrt_yolox',
            plugin='autoware::tensorrt_yolox::TrtYoloXNode',
            name=f'tensorrt_yolox_{i}',
            remappings=[('~/in/image', raw),
                        ('~/out/objects', f'/perception/object_recognition/detection/rois{i}'),
                        ('~/out/mask', f'/perception/object_recognition/detection/mask{i}')],
            parameters=[f'{yolox_share}/config/yolox_s_plus_opt.param.yaml', yolox_params],
            extra_arguments=intra))
    return [ComposableNodeContainer(
        name='camera_perception_container', namespace='', package='rclcpp_components',
        executable='component_container_mt', composable_node_descriptions=nodes, output='screen')]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('cameras', default_value='0,1,2,3,4,5',
                              description='comma-separated camera indices to run YOLOX on'),
        DeclareLaunchArgument('data_path', default_value='~/autoware_data/ml_models'),
        SetParameter(name='use_sim_time', value=True),
        OpaqueFunction(function=make_container),
    ])
