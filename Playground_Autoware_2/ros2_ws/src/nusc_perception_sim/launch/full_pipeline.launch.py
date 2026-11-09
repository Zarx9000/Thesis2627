"""The whole simulator: replay -> Autoware perception -> planning-ready outputs (+ dashboard).

  ros2 launch nusc_perception_sim full_pipeline.launch.py                      # everything, dashboard on :8080
  ros2 launch nusc_perception_sim full_pipeline.launch.py cameras:=0 rate:=0.5  # one camera, half speed
  ros2 launch nusc_perception_sim full_pipeline.launch.py gui:=false bag:=/home/aw/data/bags/scene-0103

Oracle diagnostics (see docs/03_error_budget.md and camera_object_lifter.py):
  ... input_mode:=gt_2d_oracle        lift ground-truth 2D boxes instead of YOLOX boxes
  ... range_source:=lidar_oracle      take the range from LiDAR (bag made with --lidar)

Who starts the bag player and the tracker?
  gui:=true  -> the dashboard does (so its scene picker / restart buttons can control them;
               the tracker is restarted with every scene restart to clear old tracks)
  gui:=false -> this launch file does, once
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction)
from launch.conditions import IfCondition
from launch.launch_description_sources import AnyLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration as LC
from launch_ros.actions import Node, SetParameter

PKG = 'nusc_perception_sim'


def nodes(context):
    share = get_package_share_directory(PKG)
    cams = [f'camera{c.strip()}' for c in LC('cameras').perform(context).split(',') if c.strip()]
    bag = os.path.expanduser(LC('bag').perform(context))
    rate = LC('rate').perform(context)
    gui = LC('gui').perform(context).lower() == 'true'
    actions = []

    if not gui:
        actions.append(ExecuteProcess(
            cmd=['ros2', 'bag', 'play', bag, '--clock', '100', '--rate', rate,
                 '--delay', LC('start_delay').perform(context)],
            output='screen', name='bag_player'))

    actions.append(IncludeLaunchDescription(
        AnyLaunchDescriptionSource(os.path.join(share, 'launch', 'camera_perception.launch.py')),
        launch_arguments={'cameras': LC('cameras').perform(context)}.items()))

    actions.append(Node(package=PKG, executable='camera_object_lifter', output='screen',
                        parameters=[{'cameras': cams,
                                     'input_mode': LC('input_mode').perform(context),
                                     'range_source': LC('range_source').perform(context)}]))

    if not gui:  # with the dashboard, the dashboard (re)starts the tracker on every scene restart
        actions.append(IncludeLaunchDescription(
            AnyLaunchDescriptionSource(os.path.join(share, 'launch', 'tracker.launch.py'))))

    actions.append(Node(package=PKG, executable='simple_predictor', output='screen'))
    actions.append(Node(package=PKG, executable='camera_occupancy_grid', output='screen',
                        parameters=[{'cameras': cams}]))
    actions.append(Node(package=PKG, executable='evaluator', output='screen',
                        parameters=[{'results_dir': os.path.expanduser('~/data/results')}]))
    if gui:
        actions.append(Node(package=PKG, executable='dashboard', output='screen',
                            parameters=[{'bag': bag, 'rate': float(rate), 'cameras': cams,
                                         'start_delay': float(LC('start_delay').perform(context))}]))
    return actions


def generate_launch_description():
    share = get_package_share_directory(PKG)
    return LaunchDescription([
        DeclareLaunchArgument('bag', default_value='~/data/bags/scene-0061'),
        DeclareLaunchArgument('cameras', default_value='0,1,2,3,4,5'),
        DeclareLaunchArgument('rate', default_value='1.0', description='replay speed factor'),
        DeclareLaunchArgument('start_delay', default_value='25.0',
                              description='[s] wait for the YOLOX engines to load before replaying'),
        DeclareLaunchArgument('gui', default_value='true', description='web dashboard on :8080'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('input_mode', default_value='yolox', description="lifter input: yolox | gt_2d_oracle"),
        DeclareLaunchArgument('range_source', default_value='flat_ground',
                              description='lifter range: flat_ground | lidar_oracle'),
        # Every node follows the bag's /clock instead of the wall clock.
        SetParameter(name='use_sim_time', value=True),
        OpaqueFunction(function=nodes),
        # RViz resets itself on every bag loop (time jumps back) and that reset occasionally
        # crashes (std::system_error); respawn so a loop never leaves you without a window.
        Node(package='rviz2', executable='rviz2', arguments=['-d', os.path.join(share, 'rviz', 'pipeline.rviz')],
             respawn=True, respawn_delay=2.0, condition=IfCondition(LC('rviz'))),
        # Ego car graphic: one link (base_link), no joints, so it publishes /robot_description only.
        Node(package='robot_state_publisher', executable='robot_state_publisher',
             parameters=[{'robot_description': open(os.path.join(share, 'rviz', 'ego_car.urdf')).read()}],
             condition=IfCondition(LC('rviz'))),
    ])
