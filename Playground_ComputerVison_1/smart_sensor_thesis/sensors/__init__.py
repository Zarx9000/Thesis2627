"""
sensors -- Frame sources (datasets now, CARLA in phase 2) and the simulated SmartSensorNode.
"""

import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

SOURCE_TYPES = ("kitti_raw", "cityscapes", "bdd100k", "image_folder", "dsec", "carla")


def _path(p):
    return p if p is None or os.path.isabs(p) else os.path.join(HERE, p)


def make_source(cfg):
    """Build the frame source named in cfg['source']['type']."""
    s = cfg["source"]
    kind, n = s["type"], s.get("max_frames")
    o = s.get(kind, {}) or {}
    if kind == "kitti_raw":
        from sensors.kitti_raw import KittiRawSource
        return KittiRawSource(_path(o.get("seq_dir")), max_frames=n)
    if kind == "cityscapes":
        from sensors.cityscapes import CityscapesSource
        return CityscapesSource(_path(o["root"]), o.get("split", "val"), o.get("city"),
                                o.get("hood_rows", 200), max_frames=n)
    if kind == "bdd100k":
        from sensors.bdd100k import Bdd100kSource
        return Bdd100kSource(_path(o["root"]), o.get("split", "val"), _path(o.get("labels")),
                             o.get("hfov_deg", 70), o.get("cam_height", 1.4), max_frames=n)
    if kind == "image_folder":
        from sensors.image_folder import ImageFolderSource
        return ImageFolderSource(_path(o["path"]), o.get("fps", 10), o.get("is_video", True),
                                 o.get("hfov_deg", 60), o.get("cam_height", 1.4), max_frames=n)
    if kind == "dsec":
        from sensors.dsec import DsecSource
        return DsecSource(_path(o["seq_dir"]), max_frames=n)
    if kind == "carla":
        from sensors.carla_camera import CarlaCameraSource
        return CarlaCameraSource(o.get("host", "localhost"), o.get("port", 2000), o.get("width", 1242),
                                 o.get("height", 375), o.get("fov_deg", 81), o.get("fps", 10),
                                 o.get("cam_height", 1.65), max_frames=n or 300)
    raise ValueError(f"unknown source type {kind!r}, pick one of {SOURCE_TYPES}")
