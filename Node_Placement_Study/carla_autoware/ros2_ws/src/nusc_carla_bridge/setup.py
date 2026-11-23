"""
setup.py -- ament_python package definition of the CARLA -> Autoware bridge (nusc_carla_bridge).

Installs the bridge node (console script `nusc_carla_bridge`), the sensor mappings in config/ and the launch files.
Only regular files are installed from config/ and launch/, so a stray __pycache__ folder cannot break the build.
Build inside the container: scripts/container.sh ws
"""
import os
from glob import glob

from setuptools import setup

package_name = "nusc_carla_bridge"


def files(pattern):
    """Regular files matching pattern (folders such as __pycache__ are skipped)."""
    return [f for f in glob(pattern) if os.path.isfile(f)]


setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", files("config/*")),
        ("share/" + package_name + "/launch", files("launch/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": ["nusc_carla_bridge = nusc_carla_bridge.bridge:main"]},
)
