"""
setup.py -- ament_python package definition of nusc_perception_sim (nuScenes replay through Autoware perception).

Installs the six console-script nodes (bag writer, camera object lifter, predictor, occupancy grid, evaluator,
web dashboard), the launch / config / rviz files and the dashboard web assets. Build inside the container
(see ../../../README.md).
"""
import os
from glob import glob

from setuptools import setup

package_name = 'nusc_perception_sim'


def tree(src):
    """data_files entries that install a folder recursively under share/<pkg>/<src>."""
    out = []
    for root, _, files in os.walk(src):
        if files:
            out.append((os.path.join('share', package_name, root), [os.path.join(root, f) for f in files]))
    return out


setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*')),
        ('share/' + package_name + '/config', glob('config/*')),
        ('share/' + package_name + '/rviz', glob('rviz/*')),
    ] + tree('dashboard'),
    install_requires=['setuptools'],
    zip_safe=True,
    entry_points={
        'console_scripts': [
            'nuscenes_to_bag = nusc_perception_sim.nuscenes_to_bag:main',
            'camera_object_lifter = nusc_perception_sim.camera_object_lifter:main',
            'simple_predictor = nusc_perception_sim.simple_predictor:main',
            'camera_occupancy_grid = nusc_perception_sim.camera_occupancy_grid:main',
            'evaluator = nusc_perception_sim.evaluator:main',
            'dashboard = nusc_perception_sim.dashboard_node:main',
        ],
    },
)
