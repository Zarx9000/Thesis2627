"""
setup.py -- ament_python package definition of the CARLA -> Autoware bridge (nusc_carla_bridge).

Installs the bridge node (console script `nusc_carla_bridge`), the sensor mappings in config/ and the launch files.
Build inside the container: scripts/container.sh ws
"""
from glob import glob
from setuptools import setup

package_name = "nusc_carla_bridge"
setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        ("share/" + package_name + "/config", glob("config/*")),
        ("share/" + package_name + "/launch", glob("launch/*")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    entry_points={"console_scripts": ["nusc_carla_bridge = nusc_carla_bridge.bridge:main"]},
)
