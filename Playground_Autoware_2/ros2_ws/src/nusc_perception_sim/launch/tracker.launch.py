"""Autoware multi_object_tracker, fed by our camera lifter.

Separate file because the dashboard (re)starts it: the tracker keeps its tracks when
simulated time jumps back (scene restart, loop, seek), so a clean restart is the reset.
  ros2 launch nusc_perception_sim tracker.launch.py
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch_ros.actions import SetParameter


def generate_launch_description():
    share = get_package_share_directory('nusc_perception_sim')
    tracker = os.path.join(get_package_share_directory('autoware_multi_object_tracker'),
                           'launch', 'multi_object_tracker.launch.xml')
    return LaunchDescription([
        SetParameter(name='use_sim_time', value=True),
        IncludeLaunchDescription(
            AnyLaunchDescriptionSource(tracker),
            launch_arguments={
                'input/detection01/objects': '/perception/object_recognition/detection/objects',
                'input/detection01/channel': 'camera_lifted',
                'input_channels_path': os.path.join(share, 'config', 'tracker_input_channels.yaml'),
                'output/objects': '/perception/object_recognition/tracking/objects',
            }.items()),
    ])
