"""
layout_io.py -- Load a simulator-neutral layout (layouts/<name>.yaml, written by export_layout.py).

    from layout_io import load, to_carla_transform
    lay = load("many_nodes_study/placement_study/layouts/C90_mixed_native_sides.yaml")
    for cam in lay["cameras"]:
        x, y, z, roll, pitch, yaw = to_carla_transform(cam["pose_xyz_rpy"], lay)   # CARLA actor frame, y right

Kept free of any dependency on the CARLA + Autoware baseline project.
"""
import yaml


def load(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def to_carla_transform(pose_xyz_rpy, layout):
    """Ego-frame pose (x fwd, y left, z up, deg) -> CARLA actor frame (x fwd, y right, z up; roll, pitch, yaw in deg).
    The ego origin sits at ego_origin_in_actor_frame_m in a y-left actor frame; CARLA's y and yaw are mirrored."""
    x, y, z, roll, pitch, yaw = pose_xyz_rpy
    ox, oy, oz = layout["vehicle"]["ego_origin_in_actor_frame_m"]
    return x + ox, -(y + oy), z + oz, -roll, pitch, -yaw
